"""Train DWA model — 3-phase schedule with auxiliary losses.

Phase 1: Fixed top-k, warmup (k=16, softmax weights, γ starts at 0.01)
Phase 2: Gate activation (sigmoid gate enabled, λ 1→5, aux losses)
Phase 3: Sharpening (λ 5→10, cosine decay)
"""

import os

os.environ["TOKENIZERS_PARALLELISM"] = "false"

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax.training import train_state
from tokenizers import Tokenizer, models, trainers, pre_tokenizers
from datasets import load_dataset

from dwa_experiment.config import (
    DWAConfig,
    DWABaseConfig,
    DWARetrieverConfig,
    DWAAssemblerConfig,
    DWATrainConfig,
)
from dwa_experiment.model import DWAModel


def train_tokenizer(texts, vocab_size):
    tok = Tokenizer(models.BPE(unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size, special_tokens=["<pad>", "<unk>", "<bos>", "<eos>"]
    )
    tok.train_from_iterator(texts, trainer=trainer)
    tok.enable_padding()
    return tok


def prepare_batches(texts, tokenizer, seq_len, batch_size):
    all_ids = []
    for text in texts:
        if len(text.strip()) > 30:
            all_ids.extend(tokenizer.encode(text).ids)
    n_batches = len(all_ids) // (batch_size * (seq_len + 1))
    total = n_batches * batch_size * (seq_len + 1)
    all_ids = all_ids[:total]
    tokens = np.array(all_ids, dtype=np.int32).reshape(
        n_batches, batch_size, seq_len + 1
    )
    return tokens[:, :, :-1], tokens[:, :, 1:], n_batches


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


def compute_loss(
    params, model, input_ids, target_ids, config, sharpness, util_ema=None
):
    outputs = model.apply(
        {"params": params}, input_ids, sharpness=sharpness, deterministic=True
    )

    logits = outputs["logits"]
    ce = optax.softmax_cross_entropy_with_integer_labels(logits, target_ids).mean()
    loss = ce * config.train.task_weight

    # Assembly norm loss: ||W_dynamic||²_F / (d_B * d_A)
    w_base = params["assembler"]["W_base"]
    w_base_norm = jnp.sum(w_base**2) / (w_base.shape[0] * w_base.shape[1])
    loss = loss + config.train.norm_weight * w_base_norm

    # Weight entropy (sparsity)
    weights = outputs["weights"]
    entropy = -jnp.sum(weights * jnp.log(weights + 1e-8), axis=-1).mean()
    loss = loss + config.train.sparse_weight * entropy

    # Key diversity loss: penalize cosine similarity between retrieved keys
    if config.train.div_weight > 0:
        indices = outputs["indices"]
        k = indices.shape[-1]
        if k > 1:
            retrieved = params["retriever"]["pool"][indices]
            normed = retrieved / (
                jnp.linalg.norm(retrieved, axis=-1, keepdims=True) + 1e-8
            )
            sim = jnp.einsum("bkd,bld->bkl", normed, normed)
            mask = 1 - jnp.eye(k)[None, :, :]
            div_loss = (sim * mask).sum() / (k * (k - 1) + 1e-8)
            loss = loss + config.train.div_weight * div_loss.mean()

    # Pool utilization loss (with EMA)
    if util_ema is not None and config.train.util_weight > 0:
        n_retrieved = outputs["n_retrieved_mean"]
        loss = loss + config.train.util_weight * (
            -jnp.log(1 - jnp.exp(-config.train.util_beta * n_retrieved)) + 1e-8
        )

    metrics = {
        "total_loss": loss,
        "ce_loss": ce,
        "n_retrieved": outputs["n_retrieved_mean"],
        "gate_entropy": outputs["gate_entropy"],
        "w_base_norm": w_base_norm,
    }
    return loss, metrics


def create_train_state(config, rng, input_shape=(1, 32)):
    model = DWAModel(config)
    rng, init_rng = jax.random.split(rng)
    dummy = jnp.ones(input_shape, dtype=jnp.int32)
    variables = model.init(init_rng, dummy, sharpness=1.0)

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

    optimizer = optax.chain(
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

    state = train_state.TrainState.create(
        apply_fn=model.apply, params=variables["params"], tx=optimizer
    )
    return state, model, variables


def main():
    print("=" * 70)
    print("DWA: Dynamic Weight Assembly — Small Validation Experiment")
    print("=" * 70)

    SEQ_LEN = 64
    BATCH_SIZE = 32
    VOCAB_SIZE = 2048

    config = DWAConfig(
        base=DWABaseConfig(
            vocab_size=VOCAB_SIZE,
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
            n_vectors=512,
            vector_dim=2048,
            n_aspects=2,
            aspect_dim=32,
            k_max=16,
            temperature=1.0,
            threshold_init=0.3,
            sharpness_init=1.0,
            load_balance_weight=0.1,
            diversity_weight=0.01,
        ),
        assembler=DWAAssemblerConfig(
            d_a=64,
            d_b=64,
            rank_per_vector=4,
            gamma_init=0.01,
            use_residual=True,
        ),
        train=DWATrainConfig(
            learning_rate=1e-4,
            pool_learning_rate=3e-5,
            threshold_learning_rate=1e-3,
            gamma_learning_rate=1e-3,
            warmup_steps=100,
            total_steps=5000,
            batch_size=BATCH_SIZE,
            phase1_steps=1000,
            phase2_steps=2000,
            sharpness_start=1.0,
            sharpness_mid=5.0,
            sharpness_end=10.0,
            task_weight=1.0,
            util_weight=0.1,
            div_weight=0.01,
            norm_weight=0.001,
            sparse_weight=0.01,
        ),
        seed=42,
    )

    # Verify dimensions
    d_u = config.assembler.d_b * config.assembler.rank_per_vector
    d_v = config.assembler.rank_per_vector * config.assembler.d_a
    d_bias = config.assembler.d_b
    D = config.retriever.vector_dim
    print(
        f"\nVector layout: U={d_u}, V={d_v}, b={d_bias}, total={d_u + d_v + d_bias}, D={D}, padding={D - d_u - d_v - d_bias}"
    )
    print(f"Effective rank per vector: r={config.assembler.rank_per_vector}")
    print(
        f"Max effective rank: k_max×r = {config.retriever.k_max}×{config.assembler.rank_per_vector} = {config.retriever.k_max * config.assembler.rank_per_vector}"
    )

    # Data
    dataset = load_dataset("wikitext", "wikitext-2-raw-v1")
    train_texts = [t for t in dataset["train"]["text"] if len(t.strip()) > 30][:8000]
    val_texts = [t for t in dataset["validation"]["text"] if len(t.strip()) > 30]
    print(f"Train: {len(train_texts)} texts, Val: {len(val_texts)} texts")

    tokenizer = train_tokenizer(train_texts, VOCAB_SIZE)
    train_in, train_tgt, n_train = prepare_batches(
        train_texts, tokenizer, SEQ_LEN, BATCH_SIZE
    )
    val_in, val_tgt, n_val = prepare_batches(val_texts, tokenizer, SEQ_LEN, BATCH_SIZE)
    print(f"Train batches: {n_train}, Val batches: {n_val}")

    # Initialize
    rng = jax.random.PRNGKey(config.seed)
    state, model, variables = create_train_state(config, rng, (BATCH_SIZE, SEQ_LEN))

    n_params = sum(x.size for x in jax.tree.leaves(state.params))
    print(f"Total params: {n_params:,}")
    pool_params = state.params["retriever"]["pool"].size
    print(
        f"Pool params: {pool_params:,} ({pool_params / n_params * 100:.1f}% of total)"
    )

    # Training
    @jax.jit
    def train_step(state, input_ids, target_ids, sharpness):
        def loss_fn(params):
            return compute_loss(params, model, input_ids, target_ids, config, sharpness)

        (loss, metrics), grads = jax.value_and_grad(loss_fn, has_aux=True)(state.params)
        state = state.apply_gradients(grads=grads)
        metrics["sharpness"] = sharpness
        metrics["loss"] = loss
        return state, metrics

    @jax.jit
    def eval_step(state, input_ids, target_ids):
        outputs = model.apply(
            {"params": state.params},
            input_ids,
            sharpness=config.train.sharpness_end,
            deterministic=True,
        )
        ce = optax.softmax_cross_entropy_with_integer_labels(
            outputs["logits"], target_ids
        ).mean()
        return jnp.exp(ce), outputs["n_retrieved_mean"]

    print("\n" + "=" * 70)
    print("PHASE 1: Warmup — Fixed top-k, softmax weights")
    print("=" * 70)

    for step in range(config.train.phase1_steps):
        rng, sr = jax.random.split(rng)
        idx = int(jax.random.randint(sr, (), 0, n_train))
        state, m = train_step(
            state,
            train_in[idx],
            train_tgt[idx],
            float(get_sharpness(step, config.train)),
        )
        if (step + 1) % 100 == 0:
            print(
                f"  Step {step + 1}: loss={float(m['loss']):.4f} n_ret={float(m['n_retrieved']):.1f} ent={float(m['gate_entropy']):.4f}"
            )

    # Quick validation
    val_losses = []
    for i in range(min(10, n_val)):
        ppl, n_ret = eval_step(state, val_in[i], val_tgt[i])
        val_losses.append(float(ppl))
    print(
        f"  Phase 1 val PPL: {np.mean(val_losses):.2f}, avg n_retrieved: {float(n_ret):.1f}"
    )

    print("\n" + "=" * 70)
    print("PHASE 2: Gate Activation — Sigmoid gate, λ 1→5")
    print("=" * 70)

    for step in range(config.train.phase2_steps):
        rng, sr = jax.random.split(rng)
        idx = int(jax.random.randint(sr, (), 0, n_train))
        actual_step = config.train.phase1_steps + step
        sharpness = float(get_sharpness(actual_step, config.train))
        state, m = train_step(state, train_in[idx], train_tgt[idx], sharpness)
        if (step + 1) % 200 == 0:
            print(
                f"  Step {step + 1}: loss={float(m['loss']):.4f} n_ret={float(m['n_retrieved']):.1f} "
                f"sharp={float(m['sharpness']):.2f} ent={float(m['gate_entropy']):.4f}"
            )

    val_losses = []
    n_rets = []
    for i in range(min(10, n_val)):
        ppl, n_ret = eval_step(state, val_in[i], val_tgt[i])
        val_losses.append(float(ppl))
        n_rets.append(float(n_ret))
    print(
        f"  Phase 2 val PPL: {np.mean(val_losses):.2f}, avg n_retrieved: {np.mean(n_rets):.1f}"
    )

    print("\n" + "=" * 70)
    print("PHASE 3: Sharpening — λ 5→10")
    print("=" * 70)

    remaining = (
        config.train.total_steps - config.train.phase1_steps - config.train.phase2_steps
    )
    for step in range(remaining):
        rng, sr = jax.random.split(rng)
        idx = int(jax.random.randint(sr, (), 0, n_train))
        actual_step = config.train.phase1_steps + config.train.phase2_steps + step
        sharpness = float(get_sharpness(actual_step, config.train))
        state, m = train_step(state, train_in[idx], train_tgt[idx], sharpness)
        if (step + 1) % 200 == 0:
            print(
                f"  Step {step + 1}: loss={float(m['loss']):.4f} n_ret={float(m['n_retrieved']):.1f} "
                f"sharp={float(m['sharpness']):.2f}"
            )

    val_losses = []
    n_rets = []
    for i in range(min(10, n_val)):
        ppl, n_ret = eval_step(state, val_in[i], val_tgt[i])
        val_losses.append(float(ppl))
        n_rets.append(float(n_ret))
    print(
        f"  Phase 3 val PPL: {np.mean(val_losses):.2f}, avg n_retrieved: {np.mean(n_rets):.1f}"
    )

    # === GRADIENT FLOW VERIFICATION ===
    print("\n" + "=" * 70)
    print("GRADIENT FLOW VERIFICATION")
    print("=" * 70)

    rng, grad_rng = jax.random.split(rng)
    idx = int(jax.random.randint(grad_rng, (), 0, n_train))
    inputs = train_in[idx]
    targets = train_tgt[idx]

    def loss_for_grad(params):
        out = model.apply({"params": params}, inputs, sharpness=5.0, deterministic=True)
        return optax.softmax_cross_entropy_with_integer_labels(
            out["logits"], targets
        ).mean()

    grads = jax.grad(loss_for_grad)(state.params)

    print("\nGradient norms by component:")
    for key in ["part_a", "part_b", "retriever", "assembler"]:
        if key in grads:
            g_norm = sum(jnp.sum(g**2) for g in jax.tree.leaves(grads[key])) ** 0.5
            p_norm = (
                sum(jnp.sum(p**2) for p in jax.tree.leaves(state.params[key])) ** 0.5
            )
            print(
                f"  {key:12s}: grad_norm={float(g_norm):.6f}  param_norm={float(p_norm):.6f}  ratio={float(g_norm / (p_norm + 1e-8)):.6f}"
            )

    # Verify dual gradient path to pool vectors
    pool_grad = grads["retriever"]["pool"]
    pool_grad_norm = float(jnp.sqrt(jnp.sum(pool_grad**2)))
    pool_nonzero = float(jnp.sum(jnp.abs(pool_grad) > 1e-8)) / pool_grad.size * 100
    print(f"\nPool gradient: norm={pool_grad_norm:.6f}, nonzero%={pool_nonzero:.1f}%")
    print(
        "(Should be ~5-20% nonzero — vectors above threshold get gradient through sigmoid gate)"
    )

    # Verify gamma is being updated
    gamma_val = float(state.params["assembler"]["gamma"])
    print(f"\nGamma (residual scale): {gamma_val:.6f} (started at 0.01)")
    threshold_val = float(state.params["retriever"]["threshold"])
    print(f"Threshold: {threshold_val:.4f}")

    # Text generation test
    print("\n" + "=" * 70)
    print("TEXT GENERATION TEST")
    print("=" * 70)

    def generate(params, prompt, tokenizer, seq_len, max_new=30):
        prompt_ids = tokenizer.encode(prompt).ids[:seq_len]
        generated = list(prompt_ids)
        for _ in range(max_new):
            cur = generated[-seq_len:]
            pad = cur + [0] * (seq_len - len(cur))
            out = model.apply(
                {"params": params},
                jnp.array([pad], dtype=jnp.int32),
                sharpness=5.0,
                deterministic=True,
            )
            next_tok = int(jnp.argmax(out["logits"][0, len(cur) - 1]))
            generated.append(next_tok)
        return tokenizer.decode(generated)

    for prompt in ["The history of", "In the year", "The king of"]:
        text = generate(state.params, prompt, tokenizer, SEQ_LEN)
        print(f"  '{prompt}' → {text[:120]}")


if __name__ == "__main__":
    main()
