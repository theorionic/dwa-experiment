"""Train DWA on synthetic data with verifiable patterns and compare outputs."""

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

SEQ_LEN = 32
BATCH_SIZE = 16
TOTAL_STEPS = 10000
N_PATTERNS = 8
VOCAB_SIZE = 64


def generate_synthetic_data(n_batches, rng):
    pattern_templates = []
    for p in range(N_PATTERNS):
        tokens = list(range(p * 6, p * 6 + 6))
        pattern_templates.append(tokens)

    sequences = []
    targets = []
    for _ in range(n_batches * BATCH_SIZE):
        p = rng.randint(0, N_PATTERNS)
        seq = [pattern_templates[p][i % 6] for i in range(SEQ_LEN + 1)]
        sequences.append(seq[:SEQ_LEN])
        targets.append(seq[1 : SEQ_LEN + 1])

    input_ids = np.array(sequences, dtype=np.int32).reshape(
        n_batches, BATCH_SIZE, SEQ_LEN
    )
    target_ids = np.array(targets, dtype=np.int32).reshape(
        n_batches, BATCH_SIZE, SEQ_LEN
    )
    return input_ids, target_ids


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


def compute_loss(params, model, input_ids, target_ids, config, sharpness):
    outputs = model.apply(
        {"params": params}, input_ids, sharpness=sharpness, deterministic=True
    )
    logits = outputs["logits"]
    ce = optax.softmax_cross_entropy_with_integer_labels(logits, target_ids).mean()
    loss = ce * config.train.task_weight

    w_base = params["assembler"]["W_base"]
    w_base_norm = jnp.sum(w_base**2) / (w_base.shape[0] * w_base.shape[1])
    loss = loss + config.train.norm_weight * w_base_norm

    weights = outputs["weights"]
    entropy = -jnp.sum(weights * jnp.log(weights + 1e-8), axis=-1).mean()
    loss = loss + config.train.sparse_weight * entropy

    indices = outputs["indices"]
    k = indices.shape[-1]
    if k > 1:
        retrieved = params["retriever"]["pool"][indices]
        normed = retrieved / (jnp.linalg.norm(retrieved, axis=-1, keepdims=True) + 1e-8)
        sim = jnp.einsum("bkd,bld->bkl", normed, normed)
        mask = 1 - jnp.eye(k)[None, :, :]
        div_loss = (sim * mask).sum() / (k * (k - 1) + 1e-8)
        loss = loss + config.train.div_weight * div_loss.mean()

    metrics = {
        "ce_loss": ce,
        "n_retrieved": outputs["n_retrieved_mean"],
        "gate_entropy": outputs["gate_entropy"],
    }
    return loss, metrics


def create_train_state(config, rng, input_shape):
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
        apply_fn=model.apply, params=params, tx=optimizer
    )
    return state, model, variables


def evaluate_pattern_accuracy(model, params, input_ids, target_ids, sharpness=5.0):
    correct = 0
    total = 0
    for i in range(input_ids.shape[0]):
        out = model.apply(
            {"params": params}, input_ids[i], sharpness=sharpness, deterministic=True
        )
        preds = jnp.argmax(out["logits"], axis=-1)
        matches = jnp.sum(preds == target_ids[i])
        correct += int(matches)
        total += target_ids[i].size
    return correct / total


def main():
    print("=" * 70)
    print("DWA: Synthetic Data Experiment — Pattern Learning & Output Verification")
    print("=" * 70)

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
            n_vectors=256,
            vector_dim=2048,
            n_aspects=2,
            aspect_dim=32,
            k_max=16,
            k_min=4,
            temperature=1.0,
            threshold_init=0.1,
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
            warmup_steps=200,
            total_steps=TOTAL_STEPS,
            batch_size=BATCH_SIZE,
            phase1_steps=2000,
            phase2_steps=3000,
            sharpness_start=1.0,
            sharpness_mid=5.0,
            sharpness_end=8.0,
            task_weight=1.0,
            util_weight=0.05,
            div_weight=0.005,
            norm_weight=0.001,
            sparse_weight=0.005,
        ),
        seed=42,
    )

    d_u = config.assembler.d_b * config.assembler.rank_per_vector
    d_v = config.assembler.rank_per_vector * config.assembler.d_a
    d_bias = config.assembler.d_b
    D = config.retriever.vector_dim
    print(
        f"\nVector layout: U={d_u}, V={d_v}, b={d_bias}, total={d_u + d_v + d_bias}, D={D}"
    )
    print(
        f"Effective rank: k_max×r = {config.retriever.k_max}×{config.assembler.rank_per_vector} = {config.retriever.k_max * config.assembler.rank_per_vector}"
    )
    print(f"k_min={config.retriever.k_min} (minimum guaranteed retrievals)")

    np_rng = np.random.RandomState(42)
    n_train_batches = 500
    n_val_batches = 50
    train_in, train_tgt = generate_synthetic_data(n_train_batches, np_rng)
    val_rng = np.random.RandomState(123)
    val_in, val_tgt = generate_synthetic_data(n_val_batches, val_rng)
    print(f"Train: {n_train_batches} batches, Val: {n_val_batches} batches")
    print(f"Patterns: {N_PATTERNS} distinct recurring sequences (vocab={VOCAB_SIZE})")

    rng = jax.random.PRNGKey(config.seed)
    state, model, variables = create_train_state(config, rng, (BATCH_SIZE, SEQ_LEN))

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
    def eval_step(state, input_ids, target_ids, sharpness):
        out = model.apply(
            {"params": state.params}, input_ids, sharpness=sharpness, deterministic=True
        )
        ce = optax.softmax_cross_entropy_with_integer_labels(
            out["logits"], target_ids
        ).mean()
        return jnp.exp(ce), out["n_retrieved_mean"]

    print("\n" + "=" * 70)
    print("PHASE 1: Warmup — Fixed top-k")
    print("=" * 70)

    for step in range(config.train.phase1_steps):
        idx = np_rng.randint(0, n_train_batches)
        sharpness = float(get_sharpness(step, config.train))
        state, m = train_step(state, train_in[idx], train_tgt[idx], sharpness)
        if (step + 1) % 500 == 0:
            print(
                f"  Step {step + 1}: loss={float(m['loss']):.4f} n_ret={float(m['n_retrieved']):.1f}"
            )

    val_ppls = []
    for i in range(min(10, n_val_batches)):
        ppl, n_ret = eval_step(state, val_in[i], val_tgt[i], config.train.sharpness_end)
        val_ppls.append(float(ppl))
    phase1_ppl = np.mean(val_ppls)
    print(f"  Phase 1 val PPL: {phase1_ppl:.2f}")

    print("\n" + "=" * 70)
    print("PHASE 2: Gate Activation")
    print("=" * 70)

    for step in range(config.train.phase2_steps):
        actual_step = config.train.phase1_steps + step
        idx = np_rng.randint(0, n_train_batches)
        sharpness = float(get_sharpness(actual_step, config.train))
        state, m = train_step(state, train_in[idx], train_tgt[idx], sharpness)
        if (step + 1) % 500 == 0:
            print(
                f"  Step {step + 1}: loss={float(m['loss']):.4f} n_ret={float(m['n_retrieved']):.1f} sharp={sharpness:.2f}"
            )

    val_ppls = []
    for i in range(min(10, n_val_batches)):
        ppl, n_ret = eval_step(state, val_in[i], val_tgt[i], config.train.sharpness_end)
        val_ppls.append(float(ppl))
    phase2_ppl = np.mean(val_ppls)
    print(f"  Phase 2 val PPL: {phase2_ppl:.2f}")

    print("\n" + "=" * 70)
    print("PHASE 3: Sharpening")
    print("=" * 70)

    remaining = (
        config.train.total_steps - config.train.phase1_steps - config.train.phase2_steps
    )
    for step in range(remaining):
        actual_step = config.train.phase1_steps + config.train.phase2_steps + step
        idx = np_rng.randint(0, n_train_batches)
        sharpness = float(get_sharpness(actual_step, config.train))
        state, m = train_step(state, train_in[idx], train_tgt[idx], sharpness)
        if (step + 1) % 500 == 0:
            print(
                f"  Step {step + 1}: loss={float(m['loss']):.4f} n_ret={float(m['n_retrieved']):.1f} sharp={sharpness:.2f}"
            )

    val_ppls = []
    val_n_rets = []
    for i in range(min(10, n_val_batches)):
        ppl, n_ret = eval_step(state, val_in[i], val_tgt[i], config.train.sharpness_end)
        val_ppls.append(float(ppl))
        val_n_rets.append(float(n_ret))
    phase3_ppl = np.mean(val_ppls)
    print(
        f"  Phase 3 val PPL: {phase3_ppl:.2f}, avg n_retrieved: {np.mean(val_n_rets):.1f}"
    )

    print("\n" + "=" * 70)
    print("GRADIENT FLOW VERIFICATION")
    print("=" * 70)

    idx = 0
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

    pool_grad = grads["retriever"]["pool"]
    pool_grad_norm = float(jnp.sqrt(jnp.sum(pool_grad**2)))
    pool_nonzero = float(jnp.sum(jnp.abs(pool_grad) > 1e-8)) / pool_grad.size * 100
    print(f"\nPool gradient: norm={pool_grad_norm:.6f}, nonzero%={pool_nonzero:.1f}%")

    gamma_val = float(state.params["assembler"]["gamma"])
    threshold_val = float(state.params["retriever"]["threshold"])
    print(f"Gamma: {gamma_val:.6f} (started at 0.01)")
    print(f"Threshold: {threshold_val:.4f}")

    print("\n" + "=" * 70)
    print("OUTPUT COMPARISON: DWA Model vs Expected Patterns")
    print("=" * 70)

    accuracy = evaluate_pattern_accuracy(
        model, state.params, val_in[:8], val_tgt[:8], sharpness=5.0
    )
    print(f"\nPattern accuracy (top-1 match): {accuracy * 100:.1f}%")

    print("\nSample predictions vs ground truth:")
    for i in range(4):
        out = model.apply(
            {"params": state.params},
            val_in[i],
            sharpness=5.0,
            deterministic=True,
        )
        preds = jnp.argmax(out["logits"], axis=-1)
        input_tokens = val_in[i][0][:12]
        target_tokens = val_tgt[i][0][:12]
        pred_tokens = preds[0][:12]
        match = "✓" if jnp.array_equal(pred_tokens, target_tokens) else "✗"
        print(f"  Input:    {list(input_tokens)}")
        print(f"  Expected: {list(target_tokens)}")
        print(f"  Got:      {list(pred_tokens)}  {match}")
        print()

    print("=" * 70)
    print("DWA vs BASE-ONLY COMPARISON")
    print("=" * 70)

    dwa_ppls = []
    for i in range(min(10, n_val_batches)):
        out = model.apply(
            {"params": state.params}, val_in[i], sharpness=5.0, deterministic=True
        )
        ce = optax.softmax_cross_entropy_with_integer_labels(
            out["logits"], val_tgt[i]
        ).mean()
        dwa_ppls.append(float(jnp.exp(ce)))

    base_logits = model.apply(
        {"params": state.params},
        val_in[0],
        deterministic=True,
        method=model.base_only,
    )
    base_ce = optax.softmax_cross_entropy_with_integer_labels(
        base_logits, val_tgt[0]
    ).mean()
    base_ppl = float(jnp.exp(base_ce))

    print(f"\nDWA PPL:       {np.mean(dwa_ppls):.2f}")
    print(f"Base-only PPL: {base_ppl:.2f}")
    if np.mean(dwa_ppls) < base_ppl:
        print("→ Dynamic path HELPS (DWA < Base-only)")
    else:
        print("→ Dynamic path does NOT help (DWA ≥ Base-only)")

    dyn_improvement = (base_ppl - np.mean(dwa_ppls)) / base_ppl * 100
    print(f"Dynamic path contribution: {dyn_improvement:+.1f}%")

    gamma_val = float(state.params["assembler"]["gamma"])
    print(f"\nFinal gamma (residual scale): {gamma_val:.4f}")
    print("(Higher gamma = dynamic path has more influence)")

    threshold_val = float(state.params["retriever"]["threshold"])
    print(f"Final threshold: {threshold_val:.4f}")
    print(f"n_retrieved at eval: {np.mean(val_n_rets):.1f}")


if __name__ == "__main__":
    main()
