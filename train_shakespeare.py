"""Train DWA on Tiny Shakespeare — character-level, with DWA vs base-only verification."""

import os

os.environ["TOKENIZERS_PARALLELISM"] = "false"

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax.training import train_state

from dwa_experiment.config import (
    DWAConfig,
    DWABaseConfig,
    DWARetrieverConfig,
    DWAAssemblerConfig,
    DWATrainConfig,
)
from dwa_experiment.model import DWAModel

SEQ_LEN = 128
BATCH_SIZE = 32
TOTAL_STEPS = 5000


def load_shakespeare(path="dwa_experiment/tiny_shakespeare.txt"):
    with open(path, "r") as f:
        text = f.read()
    chars = sorted(set(text))
    vocab_size = len(chars)
    stoi = {c: i for i, c in enumerate(chars)}
    itos = {i: c for i, c in enumerate(chars)}
    encoded = np.array([stoi[c] for c in text], dtype=np.int32)
    return encoded, vocab_size, stoi, itos


def make_batches(encoded, seq_len, batch_size):
    n_tokens = len(encoded)
    n_seqs = n_tokens // (seq_len + 1)
    total = n_seqs * (seq_len + 1)
    data = encoded[:total].reshape(n_seqs, seq_len + 1)
    n_batches = n_seqs // batch_size
    data = data[: n_batches * batch_size]
    data = data.reshape(n_batches, batch_size, seq_len + 1)
    return data[:, :, :-1], data[:, :, 1:], n_batches


def get_sharpness(step, cfg):
    if step < cfg.phase1_steps:
        return cfg.sharpness_start
    elif step < cfg.phase1_steps + cfg.phase2_steps:
        progress = (step - cfg.phase1_steps) / cfg.phase2_steps
        return cfg.sharpness_start + progress * (
            cfg.sharpness_mid - cfg.sharpness_start
        )
    else:
        progress = min(
            (step - cfg.phase1_steps - cfg.phase2_steps)
            / max(cfg.total_steps - cfg.phase1_steps - cfg.phase2_steps, 1),
            1.0,
        )
        return cfg.sharpness_mid + progress * (cfg.sharpness_end - cfg.sharpness_mid)


def make_config(vocab_size):
    return DWAConfig(
        base=DWABaseConfig(
            vocab_size=vocab_size,
            d_model=64,
            n_heads=4,
            n_layers_a=2,
            n_layers_b=2,
            d_ff=128,
            max_seq_len=SEQ_LEN,
            dropout_rate=0.0,
            query_dim=64,
        ),
        retriever=DWARetrieverConfig(
            n_vectors=256,
            vector_dim=2048,
            n_aspects=2,
            aspect_dim=32,
            k_max=16,
            k_min=4,
            temperature=0.5,
            threshold_init=0.1,
            sharpness_init=1.0,
            load_balance_weight=0.1,
            diversity_weight=0.01,
            dynamic_fetch=True,
        ),
        assembler=DWAAssemblerConfig(
            d_a=64,
            d_b=64,
            rank_per_vector=4,
            gamma_init=0.5,
            gamma_min=0.1,
            use_residual=True,
        ),
        train=DWATrainConfig(
            learning_rate=1e-4,
            pool_learning_rate=3e-5,
            threshold_learning_rate=1e-3,
            gamma_learning_rate=1e-3,
            warmup_steps=500,
            total_steps=TOTAL_STEPS,
            batch_size=BATCH_SIZE,
            phase1_steps=1000,
            phase2_steps=2000,
            sharpness_start=1.0,
            sharpness_mid=5.0,
            sharpness_end=8.0,
            task_weight=1.0,
            util_weight=0.05,
            div_weight=0.01,
            norm_weight=0.001,
            sparse_weight=0.01,
        ),
        seed=42,
    )


def create_train_state(config, rng, input_shape):
    model = DWAModel(config)
    rng, init_rng = jax.random.split(rng)
    variables = model.init(
        init_rng, jnp.ones(input_shape, dtype=jnp.int32), sharpness=1.0
    )

    schedule = optax.warmup_cosine_decay_schedule(
        init_value=1e-6,
        peak_value=config.train.learning_rate,
        warmup_steps=config.train.warmup_steps,
        decay_steps=config.train.total_steps,
    )
    pool_schedule = optax.warmup_cosine_decay_schedule(
        init_value=1e-7,
        peak_value=config.train.pool_learning_rate,
        warmup_steps=config.train.warmup_steps,
        decay_steps=config.train.total_steps,
    )
    fast_schedule = optax.warmup_cosine_decay_schedule(
        init_value=1e-6,
        peak_value=config.train.threshold_learning_rate,
        warmup_steps=config.train.warmup_steps,
        decay_steps=config.train.total_steps,
    )

    params = variables["params"]
    flat_with_path = jax.tree.leaves_with_path(params)
    _, treedef = jax.tree.flatten(params)
    flat_groups = []
    for path, _ in flat_with_path:
        name = "/".join(str(p) for p in path)
        if "pool" in name:
            flat_groups.append("pool")
        elif "threshold" in name or "gamma" in name:
            flat_groups.append("fast")
        else:
            flat_groups.append("default")
    partition = jax.tree.unflatten(treedef, flat_groups)

    tx = optax.chain(
        optax.clip_by_global_norm(1.0),
        optax.multi_transform(
            {
                "default": optax.adam(learning_rate=schedule),
                "pool": optax.adam(learning_rate=pool_schedule),
                "fast": optax.adam(learning_rate=fast_schedule),
            },
            partition,
        ),
    )
    state = train_state.TrainState.create(apply_fn=model.apply, params=params, tx=tx)
    return state, model


def compute_loss(params, model, input_ids, target_ids, config, sharpness):
    out = model.apply(
        {"params": params}, input_ids, sharpness=sharpness, deterministic=True
    )
    ce = optax.softmax_cross_entropy_with_integer_labels(
        out["logits"], target_ids
    ).mean()
    loss = ce * config.train.task_weight

    w_base = params["assembler"]["W_base"]
    loss = loss + config.train.norm_weight * jnp.sum(w_base**2) / (
        w_base.shape[0] * w_base.shape[1]
    )

    weights = out["weights"]
    entropy = -jnp.sum(weights * jnp.log(weights + 1e-8), axis=-1).mean()
    loss = loss + config.train.sparse_weight * entropy

    N = weights.shape[-1]
    pool = params["retriever"]["pool"]
    normed = pool / (jnp.linalg.norm(pool, axis=-1, keepdims=True) + 1e-8)
    sim = jnp.einsum("nd,ld->nl", normed, normed)
    mean_sim = (sim.sum() - N) / (N * (N - 1) + 1e-8)
    loss = loss + config.train.div_weight * mean_sim

    avg_weights = jnp.mean(weights, axis=0)
    uniform = jnp.ones_like(avg_weights) / N
    kl_balance = jnp.sum(avg_weights * jnp.log((avg_weights + 1e-8) / (uniform + 1e-8)))
    loss = loss + config.train.util_weight * kl_balance

    return loss, {
        "ce_loss": ce,
        "eff_k": out.get("effective_k_mean", out["n_retrieved_mean"]),
        "gamma": out["gamma_effective"],
    }


def generate(model, params, prompt_ids, itos, seq_len, max_new=200, sharpness=8.0):
    generated = list(prompt_ids)
    for _ in range(max_new):
        cur = generated[-seq_len:]
        pad = cur + [0] * (seq_len - len(cur))
        out = model.apply(
            {"params": params},
            jnp.array([pad], dtype=jnp.int32),
            sharpness=sharpness,
            deterministic=True,
        )
        next_tok = int(jnp.argmax(out["logits"][0, len(cur) - 1]))
        generated.append(next_tok)
    return "".join(itos[i] for i in generated)


def main():
    print("=" * 70)
    print("DWA: Tiny Shakespeare Training — Char-level")
    print("=" * 70)

    encoded, vocab_size, stoi, itos = load_shakespeare()
    print(f"Vocab size: {vocab_size} chars, Total tokens: {len(encoded):,}")

    n90 = int(0.9 * len(encoded))
    train_data = encoded[:n90]
    val_data = encoded[n90:]
    print(f"Train: {len(train_data):,} tokens, Val: {len(val_data):,} tokens")

    train_in, train_tgt, n_train = make_batches(train_data, SEQ_LEN, BATCH_SIZE)
    val_in, val_tgt, n_val = make_batches(val_data, SEQ_LEN, BATCH_SIZE)
    print(f"Train batches: {n_train}, Val batches: {n_val}")

    config = make_config(vocab_size)
    rng = jax.random.PRNGKey(config.seed)
    state, model = create_train_state(config, rng, (BATCH_SIZE, SEQ_LEN))

    n_params = sum(x.size for x in jax.tree.leaves(state.params))
    print(f"Total params: {n_params:,}")

    @jax.jit
    def train_step(state, input_ids, target_ids, sharpness):
        def loss_fn(params):
            return compute_loss(params, model, input_ids, target_ids, config, sharpness)

        (loss, metrics), grads = jax.value_and_grad(loss_fn, has_aux=True)(state.params)
        state = state.apply_gradients(grads=grads)
        metrics["loss"] = loss
        return state, metrics

    @jax.jit
    def eval_ppl(state, input_ids, target_ids):
        out = model.apply(
            {"params": state.params}, input_ids, sharpness=8.0, deterministic=True
        )
        ce = optax.softmax_cross_entropy_with_integer_labels(
            out["logits"], target_ids
        ).mean()
        return jnp.exp(ce)

    print("\n" + "=" * 70)
    print("TRAINING")
    print("=" * 70)

    np_rng = np.random.RandomState(42)
    for step in range(TOTAL_STEPS):
        idx = np_rng.randint(0, n_train)
        sharpness = float(get_sharpness(step, config.train))
        state, m = train_step(state, train_in[idx], train_tgt[idx], sharpness)
        if (step + 1) % 500 == 0:
            eff_k = float(m.get("eff_k", 0))
            gamma = float(m["gamma"])
            print(
                f"  Step {step + 1}: loss={float(m['loss']):.4f} "
                f"ce={float(m['ce_loss']):.4f} eff_k={eff_k:.1f} "
                f"gamma={gamma:.4f} sharp={sharpness:.2f}"
            )

    print("\n" + "=" * 70)
    print("EVALUATION: DWA vs Base-Only")
    print("=" * 70)

    dwa_ppls = []
    for i in range(min(20, n_val)):
        ppl = eval_ppl(state, val_in[i], val_tgt[i])
        dwa_ppls.append(float(ppl))

    base_ppls = []
    for i in range(min(20, n_val)):
        base_logits = model.apply(
            {"params": state.params},
            val_in[i],
            deterministic=True,
            method=model.base_only,
        )
        ce = optax.softmax_cross_entropy_with_integer_labels(
            base_logits, val_tgt[i]
        ).mean()
        base_ppls.append(float(jnp.exp(ce)))

    print(f"  DWA  PPL:   {np.mean(dwa_ppls):.2f} (std={np.std(dwa_ppls):.2f})")
    print(f"  Base PPL:   {np.mean(base_ppls):.2f} (std={np.std(base_ppls):.2f})")
    delta = np.mean(base_ppls) - np.mean(dwa_ppls)
    if delta > 0:
        print(f"  DWA wins by {delta:.2f} PPL points")
    else:
        print(f"  Base wins by {-delta:.2f} PPL points")

    gamma = float(
        state.params["assembler"]["gamma"][0]
        if state.params["assembler"]["gamma"].ndim > 0
        else state.params["assembler"]["gamma"]
    )
    threshold = float(
        state.params["retriever"]["threshold"][0]
        if state.params["retriever"]["threshold"].ndim > 0
        else state.params["retriever"]["threshold"]
    )
    print(f"  Gamma: {gamma:.4f}, Threshold: {threshold:.4f}")

    print("\n" + "=" * 70)
    print("POOL ANALYSIS")
    print("=" * 70)

    all_active = set()
    for i in range(min(10, n_val)):
        out = model.apply(
            {"params": state.params}, val_in[i], sharpness=8.0, deterministic=True
        )
        weights = np.array(out["weights"])
        for b in range(min(BATCH_SIZE, weights.shape[0])):
            active = np.where(weights[b] > 1.0 / weights.shape[1])[0]
            all_active.update(list(active))

    pool_size = state.params["retriever"]["pool"].shape[0]
    print(
        f"  Active vectors: {len(all_active)} / {pool_size} ({len(all_active) / pool_size * 100:.1f}%)"
    )

    print("\n" + "=" * 70)
    print("TEXT GENERATION")
    print("=" * 70)

    prompts = [
        "First Citizen:\n",
        "ROMEO:\n",
        "To be, or not to",
        "The king is",
    ]
    for prompt in prompts:
        prompt_ids = [stoi.get(c, 0) for c in prompt]
        dwa_text = generate(model, state.params, prompt_ids, itos, SEQ_LEN, max_new=200)
        base_gen = list(prompt_ids)
        for _ in range(200):
            cur = base_gen[-SEQ_LEN:]
            pad = cur + [0] * (SEQ_LEN - len(cur))
            bl = model.apply(
                {"params": state.params},
                jnp.array([pad], dtype=jnp.int32),
                deterministic=True,
                method=model.base_only,
            )
        base_gen = list(prompt_ids)
        for _ in range(200):
            cur = base_gen[-SEQ_LEN:]
            pad = cur + [0] * (SEQ_LEN - len(cur))
            bl = model.apply(
                {"params": state.params},
                jnp.array([pad], dtype=jnp.int32),
                sharpness=8.0,
                deterministic=True,
                method=model.base_only,
            )
            next_tok = int(jnp.argmax(bl[0, len(cur) - 1]))
            base_gen.append(next_tok)
        base_text = "".join(itos[i] for i in base_gen)

        print(f"\n  Prompt: '{prompt}'")
        print(f"  DWA:  {repr(dwa_text[len(prompt) : len(prompt) + 150])}")
        print(f"  Base: {repr(base_text[len(prompt) : len(prompt) + 150])}")

    print("\n" + "=" * 70)
    print("FINAL SUMMARY")
    print("=" * 70)
    dwa_mean = np.mean(dwa_ppls)
    base_mean = np.mean(base_ppls)
    print(f"  DWA PPL:    {dwa_mean:.2f}")
    print(f"  Base PPL:   {base_mean:.2f}")
    print(f"  Delta:      {dwa_mean - base_mean:+.2f}")
    print(f"  Gamma:      {gamma:.4f}")
    print(
        f"  Pool used:  {len(all_active)}/{pool_size} ({len(all_active) / pool_size * 100:.1f}%)"
    )
    if dwa_mean < base_mean:
        print("  VERDICT: DWA WINS")
    else:
        print("  VERDICT: BASE WINS")


if __name__ == "__main__":
    main()
