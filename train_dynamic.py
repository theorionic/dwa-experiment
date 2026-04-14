"""Train DWA with dynamic_fetch and compare against fixed-k baseline."""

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
N_PATTERNS = 8
VOCAB_SIZE = 64
TOTAL_STEPS = 10000


def generate_synthetic_data(n_batches, rng):
    pattern_templates = []
    for p in range(N_PATTERNS):
        tokens = list(range(p * 6, p * 6 + 6))
        pattern_templates.append(tokens)
    sequences, targets = [], []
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


def make_config(dynamic_fetch):
    if dynamic_fetch:
        sparse_w = 0.01
        div_w = 0.01
        temp = 0.5
    else:
        sparse_w = 0.005
        div_w = 0.005
        temp = 1.0
    return DWAConfig(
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
            temperature=temp,
            threshold_init=0.1,
            sharpness_init=1.0,
            load_balance_weight=0.1,
            diversity_weight=0.01,
            dynamic_fetch=dynamic_fetch,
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
            div_weight=div_w,
            norm_weight=0.001,
            sparse_weight=sparse_w,
        ),
        seed=42,
    )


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
    if weights.ndim == 2 and not config.retriever.dynamic_fetch:
        entropy = -jnp.sum(weights * jnp.log(weights + 1e-8), axis=-1).mean()
        loss = loss + config.train.sparse_weight * entropy
        indices = out["indices"]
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
    elif weights.ndim == 2 and config.retriever.dynamic_fetch:
        entropy = -jnp.sum(weights * jnp.log(weights + 1e-8), axis=-1).mean()
        loss = loss + config.train.sparse_weight * entropy
        N = weights.shape[-1]
        pool = params["retriever"]["pool"]
        normed = pool / (jnp.linalg.norm(pool, axis=-1, keepdims=True) + 1e-8)
        sim = jnp.einsum("nd,ld->nl", normed, normed)
        mean_sim = (sim.sum() - N) / (N * (N - 1) + 1e-8)
        loss = loss + config.train.div_weight * mean_sim

    return loss, {
        "ce_loss": ce,
        "eff_k": out.get("effective_k_mean", out["n_retrieved_mean"]),
    }


def train_model(config, train_in, train_tgt, label):
    print(f"\n{'=' * 70}")
    print(f"TRAINING: {label}")
    print(f"{'=' * 70}")

    rng = jax.random.PRNGKey(config.seed)
    state, model = create_train_state(config, rng, (BATCH_SIZE, SEQ_LEN))

    @jax.jit
    def train_step(state, input_ids, target_ids, sharpness):
        def loss_fn(params):
            return compute_loss(params, model, input_ids, target_ids, config, sharpness)

        (loss, metrics), grads = jax.value_and_grad(loss_fn, has_aux=True)(state.params)
        state = state.apply_gradients(grads=grads)
        metrics["loss"] = loss
        return state, metrics

    np_rng = np.random.RandomState(42)
    n_train = train_in.shape[0]

    for step in range(config.train.total_steps):
        idx = np_rng.randint(0, n_train)
        sharpness = float(get_sharpness(step, config.train))
        state, m = train_step(state, train_in[idx], train_tgt[idx], sharpness)
        if (step + 1) % 2000 == 0:
            eff_k = float(m.get("eff_k", m.get("n_retrieved_mean", 0)))
            print(
                f"  Step {step + 1}: loss={float(m['loss']):.4f} eff_k={eff_k:.1f} sharp={sharpness:.2f}"
            )

    return state, model


def analyze_pool(model, state, val_in, val_tgt, label):
    print(f"\n{'=' * 70}")
    print(f"POOL ANALYSIS: {label}")
    print(f"{'=' * 70}")

    all_per_pattern_indices = {p: [] for p in range(N_PATTERNS)}
    all_unique = set()
    total_eff_k = []

    for i in range(val_in.shape[0]):
        out = model.apply(
            {"params": state.params}, val_in[i], sharpness=8.0, deterministic=True
        )
        weights = out["weights"]

        if weights.ndim == 2 and out["indices"] is not None:
            indices = out["indices"]
            for b in range(weights.shape[0]):
                unique_idx = np.unique(np.array(indices[b]))
                all_unique.update(list(unique_idx))
                for vid in unique_idx:
                    first_token = int(val_in[i][b][0])
                    pattern_id = first_token // 6
                    all_per_pattern_indices[pattern_id].append(int(vid))
        elif weights.ndim == 2:
            for b in range(weights.shape[0]):
                sig_weights = np.array(weights[b])
                active = np.where(sig_weights > 1.0 / weights.shape[1])[0]
                all_unique.update(list(active))
                eff_k = len(active)
                total_eff_k.append(eff_k)
                for vid in active:
                    first_token = int(val_in[i][b][0])
                    pattern_id = first_token // 6
                    all_per_pattern_indices[pattern_id].append(int(vid))

    pool_size = state.params["retriever"]["pool"].shape[0]
    print(
        f"  Unique vectors used: {len(all_unique)} / {pool_size} ({len(all_unique) / pool_size * 100:.1f}%)"
    )

    if total_eff_k:
        print(
            f"  Effective k per input: mean={np.mean(total_eff_k):.1f}, "
            f"min={np.min(total_eff_k)}, max={np.max(total_eff_k)}"
        )

    cross_pattern = {}
    for p in range(N_PATTERNS):
        pidx = set(all_per_pattern_indices[p]) if all_per_pattern_indices[p] else set()
        cross_pattern[p] = pidx
        print(f"  Pattern {p} (tokens {p * 6}-{p * 6 + 5}): {len(pidx)} unique vectors")

    overlaps = []
    for p1 in range(N_PATTERNS):
        for p2 in range(p1 + 1, N_PATTERNS):
            if cross_pattern[p1] and cross_pattern[p2]:
                iou = len(cross_pattern[p1] & cross_pattern[p2]) / max(
                    len(cross_pattern[p1] | cross_pattern[p2]), 1
                )
                overlaps.append(iou)
    if overlaps:
        print(f"  Average IoU between patterns: {np.mean(overlaps):.3f}")

    accuracy = 0
    total = 0
    for i in range(min(4, val_in.shape[0])):
        out = model.apply(
            {"params": state.params}, val_in[i], sharpness=8.0, deterministic=True
        )
        preds = jnp.argmax(out["logits"], axis=-1)
        accuracy += int(jnp.sum(preds == val_tgt[i]))
        total += val_tgt[i].size
    print(f"  Pattern accuracy: {accuracy / total * 100:.1f}%")

    gamma = float(state.params["assembler"]["gamma"])
    threshold = float(state.params["retriever"]["threshold"])
    print(f"  Gamma: {gamma:.4f}, Threshold: {threshold:.4f}")
    print(
        f"  Pool utilization: {len(all_unique) / pool_size * 100:.1f}% of pool active"
    )


def main():
    print("=" * 70)
    print("DWA: Dynamic Fetch vs Fixed-k Comparison")
    print("=" * 70)

    np_rng = np.random.RandomState(42)
    train_in, train_tgt = generate_synthetic_data(500, np_rng)
    val_rng = np.random.RandomState(999)
    val_in, val_tgt = generate_synthetic_data(50, val_rng)
    print(f"Train: {train_in.shape[0]} batches, Val: {val_in.shape[0]} batches")

    config_fixed = make_config(dynamic_fetch=False)
    state_fixed, model_fixed = train_model(
        config_fixed, train_in, train_tgt, "FIXED-k (k_max=16)"
    )

    config_dynamic = make_config(dynamic_fetch=True)
    state_dynamic, model_dynamic = train_model(
        config_dynamic, train_in, train_tgt, "DYNAMIC FETCH (full pool)"
    )

    analyze_pool(model_fixed, state_fixed, val_in, val_tgt, "FIXED-k")
    analyze_pool(model_dynamic, state_dynamic, val_in, val_tgt, "DYNAMIC FETCH")

    print(f"\n{'=' * 70}")
    print("SUMMARY COMPARISON")
    print(f"{'=' * 70}")
    fixed_unique = set()
    dynamic_unique = set()
    for i in range(val_in.shape[0]):
        out_f = model_fixed.apply(
            {"params": state_fixed.params}, val_in[i], sharpness=8.0, deterministic=True
        )
        if out_f["indices"] is not None:
            for b in range(BATCH_SIZE):
                fixed_unique.update(list(np.array(out_f["indices"][b])))
        out_d = model_dynamic.apply(
            {"params": state_dynamic.params},
            val_in[i],
            sharpness=8.0,
            deterministic=True,
        )
        w = np.array(out_d["weights"])
        for b in range(BATCH_SIZE):
            dynamic_unique.update(set(np.where(w[b] > 1.0 / w.shape[1])[0]))

    pool_size = 256
    print(
        f"  Pool utilization:  FIXED-k={len(fixed_unique)}/{pool_size} ({len(fixed_unique) / pool_size * 100:.1f}%)  "
        f"DYNAMIC={len(dynamic_unique)}/{pool_size} ({len(dynamic_unique) / pool_size * 100:.1f}%)"
    )


if __name__ == "__main__":
    main()
