"""Analyze pool utilization: which vectors are used, how many, and diversity."""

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
VOCAB_SIZE = 64
N_PATTERNS = 8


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


def main():
    print("=" * 70)
    print("DWA: Pool Utilization Analysis")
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
            total_steps=10000,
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

    rng = jax.random.PRNGKey(config.seed)
    state, model = create_train_state(config, rng, (BATCH_SIZE, SEQ_LEN))

    np_rng = np.random.RandomState(42)
    n_train = 500
    train_in, train_tgt = generate_synthetic_data(n_train, np_rng)

    @jax.jit
    def train_step(state, input_ids, target_ids, sharpness):
        def loss_fn(params):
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
            loss = (
                loss
                + config.train.sparse_weight
                * (-jnp.sum(weights * jnp.log(weights + 1e-8), axis=-1)).mean()
            )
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
            return loss, {"ce_loss": ce}

        (loss, metrics), grads = jax.value_and_grad(loss_fn, has_aux=True)(state.params)
        state = state.apply_gradients(grads=grads)
        return state, loss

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
            return cfg.sharpness_mid + progress * (
                cfg.sharpness_end - cfg.sharpness_mid
            )

    for step in range(config.train.total_steps):
        idx = np_rng.randint(0, n_train)
        sharpness = float(get_sharpness(step, config.train))
        state, loss = train_step(state, train_in[idx], train_tgt[idx], sharpness)

    print("\nTraining complete. Analyzing pool utilization...\n")

    val_rng = np.random.RandomState(999)
    val_in, val_tgt = generate_synthetic_data(50, val_rng)

    all_indices = []
    all_weights = []
    all_per_sample_indices = {p: [] for p in range(N_PATTERNS)}

    for i in range(50):
        out = model.apply(
            {"params": state.params}, val_in[i], sharpness=8.0, deterministic=True
        )
        indices = out["indices"]
        weights = out["weights"]

        for b in range(BATCH_SIZE):
            unique_idx = np.unique(np.array(indices[b]))
            all_indices.extend(list(unique_idx))
            all_weights.extend(list(np.array(weights[b])))

            first_token = int(val_in[i][b][0])
            pattern_id = first_token // 6
            all_per_sample_indices[pattern_id].extend(list(unique_idx))

    all_indices = np.array(all_indices)
    unique_overall, counts_overall = np.unique(all_indices, return_counts=True)

    print("=" * 70)
    print("1. POOL COVERAGE: How many of the 256 pool vectors are ever used?")
    print("=" * 70)
    print(
        f"  Unique vectors used: {len(unique_overall)} / 256 ({len(unique_overall) / 256 * 100:.1f}%)"
    )
    print(f"  Total retrieval events: {len(all_indices)}")

    sorted_idx = np.argsort(-counts_overall)
    print(f"\n  Top 10 most-used vectors:")
    for rank, si in enumerate(sorted_idx[:10]):
        vid = unique_overall[si]
        pct = counts_overall[si] / len(all_indices) * 100
        print(
            f"    #{rank + 1}: vector {vid:3d} — {counts_overall[si]:4d} times ({pct:.1f}%)"
        )

    print(f"\n  Bottom 10 least-used vectors:")
    for rank, si in enumerate(sorted_idx[-10:]):
        vid = unique_overall[si]
        pct = counts_overall[si] / len(all_indices) * 100
        print(f"    vector {vid:3d} — {counts_overall[si]:4d} times ({pct:.1f}%)")

    unused = set(range(256)) - set(unique_overall)
    print(f"\n  Completely unused vectors: {len(unused)} / 256")

    print("\n" + "=" * 70)
    print("2. PER-PATTERN ANALYSIS: Do different patterns use different vectors?")
    print("=" * 70)

    for p in range(N_PATTERNS):
        pidx = np.array(all_per_sample_indices[p])
        if len(pidx) == 0:
            print(f"  Pattern {p} (tokens {p * 6}-{p * 6 + 5}): NO retrievals")
            continue
        unique_p, counts_p = np.unique(pidx, return_counts=True)
        top3 = unique_p[np.argsort(-counts_p)[:3]]
        print(
            f"  Pattern {p} (tokens {p * 6}-{p * 6 + 5}): {len(unique_p)} unique vectors, top-3 = {list(top3)}"
        )

    cross_pattern = {}
    for p in range(N_PATTERNS):
        pidx = (
            set(all_per_sample_indices[p])
            if len(all_per_sample_indices[p]) > 0
            else set()
        )
        cross_pattern[p] = pidx

    overlaps = []
    for p1 in range(N_PATTERNS):
        for p2 in range(p1 + 1, N_PATTERNS):
            if len(cross_pattern[p1]) > 0 and len(cross_pattern[p2]) > 0:
                overlap = len(cross_pattern[p1] & cross_pattern[p2])
                union = len(cross_pattern[p1] | cross_pattern[p2])
                iou = overlap / max(union, 1)
                overlaps.append(iou)

    avg_iou = np.mean(overlaps) if overlaps else 0
    print(f"\n  Average IoU between pattern retrieval sets: {avg_iou:.3f}")
    print(f"  (0.0 = completely different vectors, 1.0 = identical)")
    if avg_iou < 0.3:
        print("  → LOW overlap: patterns use DIFFERENT pool vectors ✓")
    elif avg_iou < 0.7:
        print("  → MODERATE overlap: some shared, some unique")
    else:
        print("  → HIGH overlap: most patterns use same vectors (collapse!)")

    print("\n" + "=" * 70)
    print("3. RETRIEVAL CAPACITY ANALYSIS")
    print("=" * 70)
    k_max = config.retriever.k_max
    k_min = config.retriever.k_min
    r = config.assembler.rank_per_vector
    d_a = config.assembler.d_a
    d_b = config.assembler.d_b
    N = config.retriever.n_vectors
    print(f"  Pool size N = {N}")
    print(f"  k_max = {k_max} (max vectors per forward pass)")
    print(f"  k_min = {k_min} (min guaranteed)")
    print(f"  rank_per_vector r = {r}")
    print(f"  Max effective rank per pass: k_max × r = {k_max} × {r} = {k_max * r}")
    print(f"  Model dim d_a = d_b = {d_a}")
    print(
        f"  Full rank achievable: {k_max * r >= d_a} (k_max×r={k_max * r} {'≥' if k_max * r >= d_a else '<'} d_a={d_a})"
    )
    print(f"\n  Total assembly combinations = C(N, k_max) × permutations")
    print(f"  = C({N}, {k_max}) = {N}! / ({k_max}! × {N - k_max}!)")
    from math import comb

    print(f"  = {comb(N, k_max):,} distinct vector subsets")

    print(f"\n  If topic is very diverse:")
    print(f"  - Each input retrieves at most {k_max} vectors (out of {N})")
    print(
        f"  - If you need >{k_max} distinct concepts for one input, k_max is the bottleneck"
    )
    print(f"  - Each vector contributes a rank-{r} matrix patch (total rank = k × r)")
    print(f"  - Solutions for diverse topics:")
    print(f"    1. Increase k_max (more vectors per pass, higher compute)")
    print(f"    2. Increase r (more rank per vector, more expressive per-slot)")
    print(f"    3. Increase N (larger pool = more specialized vectors)")
    print(f"    4. Multi-hop retrieval (retrieve, assemble, re-query)")


if __name__ == "__main__":
    main()
