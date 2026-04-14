"""Train DWA v4: context-dependent synthetic data proving DWA > base-only.

Context-dependent data: same base token sequence produces different output
tokens depending on a topic marker token. Only solvable when the model
retrieves the right pool vectors for that context's transformation.

Base-only (PartA → PartB) should FAIL because it has no mechanism to
store context-dependent transformation matrices — the same input tokens
must map to different outputs per topic, which requires dynamic routing.
"""

import os

os.environ["TOKENIZERS_PARALLELISM"] = "false"

import jax
import jax.numpy as jnp
import numpy as np
import optax
from collections import Counter
from flax.training import train_state

from dwa_experiment.config import (
    DWAConfig,
    DWABaseConfig,
    DWARetrieverConfig,
    DWAAssemblerConfig,
    DWATrainConfig,
)
from dwa_experiment.model import DWAModel

# ---------------------------------------------------------------------------
# Data configuration
# ---------------------------------------------------------------------------
SEQ_LEN = 32
BATCH_SIZE = 16
N_TOPICS = 8
VOCAB_SIZE = 128
BASE_VOCAB = 16
VOCAB_SIZE_TOTAL = VOCAB_SIZE + N_TOPICS

# Topics 0-3: large shifts make the mapping very different.
# Topics 4-7: small shifts are subtler but still context-dependent.
TOPIC_SHIFTS = [0, 16, 32, 48, 1, 2, 3, 4]

TOTAL_STEPS = 10000


# ---------------------------------------------------------------------------
# Data generation
# ---------------------------------------------------------------------------
def generate_context_data(n_batches, rng):
    sequences, targets = [], []
    for _ in range(n_batches * BATCH_SIZE):
        topic = rng.randint(0, N_TOPICS)
        shift = TOPIC_SHIFTS[topic]
        topic_token = VOCAB_SIZE + topic
        base = [rng.randint(0, BASE_VOCAB) for _ in range(SEQ_LEN)]
        inp = [topic_token] + base[:-1]
        tgt = [(base[i] + shift) % VOCAB_SIZE for i in range(SEQ_LEN)]
        sequences.append(inp)
        targets.append(tgt)
    input_ids = np.array(sequences, dtype=np.int32).reshape(
        n_batches, BATCH_SIZE, SEQ_LEN
    )
    target_ids = np.array(targets, dtype=np.int32).reshape(
        n_batches, BATCH_SIZE, SEQ_LEN
    )
    return input_ids, target_ids


# ---------------------------------------------------------------------------
# Sharpness schedule (3-phase)
# ---------------------------------------------------------------------------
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


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
def make_config():
    return DWAConfig(
        base=DWABaseConfig(
            vocab_size=VOCAB_SIZE_TOTAL,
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
            phase1_steps=2000,
            phase2_steps=3000,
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


# ---------------------------------------------------------------------------
# Train state creation
# ---------------------------------------------------------------------------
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


# ---------------------------------------------------------------------------
# Loss computation
# ---------------------------------------------------------------------------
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


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def train_model(config, train_in, train_tgt):
    print(f"\n{'=' * 70}")
    print("TRAINING: DWA with Dynamic Fetch (context-dependent data)")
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
        if (step + 1) % 500 == 0:
            eff_k = float(m.get("eff_k", 0))
            gamma = float(m["gamma"])
            print(
                f"  Step {step + 1}: loss={float(m['loss']):.4f} "
                f"eff_k={eff_k:.1f} sharp={sharpness:.2f} gamma={gamma:.4f}"
            )

    return state, model


# ---------------------------------------------------------------------------
# Evaluation: per-topic accuracy
# ---------------------------------------------------------------------------
def compute_per_topic_accuracy(
    model, params, val_in, val_tgt, mode="dwa", sharpness=8.0
):
    topic_correct = {t: 0 for t in range(N_TOPICS)}
    topic_total = {t: 0 for t in range(N_TOPICS)}

    for i in range(val_in.shape[0]):
        if mode == "dwa":
            out = model.apply(
                {"params": params},
                val_in[i],
                sharpness=sharpness,
                deterministic=True,
            )
            logits = out["logits"]
        else:
            logits = model.apply(
                {"params": params},
                val_in[i],
                deterministic=True,
                method=model.base_only,
            )

        preds = jnp.argmax(logits, axis=-1)

        for b in range(val_in.shape[1]):
            first_token = int(val_in[i][b][0])
            topic = first_token - VOCAB_SIZE
            if 0 <= topic < N_TOPICS:
                matches = int(jnp.sum(preds[b] == val_tgt[i][b]))
                topic_correct[topic] += matches
                topic_total[topic] += val_tgt[i].shape[1]

    accuracies = {}
    for t in range(N_TOPICS):
        if topic_total[t] > 0:
            accuracies[t] = topic_correct[t] / topic_total[t]
        else:
            accuracies[t] = 0.0

    return accuracies


# ---------------------------------------------------------------------------
# DWA vs Base-Only comparison
# ---------------------------------------------------------------------------
def evaluate_dwa_vs_base(model, state, val_in, val_tgt):
    print(f"\n{'=' * 70}")
    print("EVALUATION: DWA vs Base-Only")
    print(f"{'=' * 70}")

    dwa_acc = compute_per_topic_accuracy(
        model, state.params, val_in, val_tgt, mode="dwa"
    )
    base_acc = compute_per_topic_accuracy(
        model, state.params, val_in, val_tgt, mode="base"
    )

    print(f"\n{'TOPIC':<8} {'DWA_ACC':>10} {'BASE_ACC':>10} {'DELTA':>10}")
    print("-" * 42)

    dwa_total = 0.0
    base_total = 0.0

    for t in range(N_TOPICS):
        shift = TOPIC_SHIFTS[t]
        d = dwa_acc[t] * 100
        b = base_acc[t] * 100
        delta = d - b
        dwa_total += dwa_acc[t]
        base_total += base_acc[t]
        print(f"  {t}({shift:>2})  {d:>8.1f}%  {b:>8.1f}%  {delta:>+7.1f}%")

    dwa_overall = dwa_total / N_TOPICS * 100
    base_overall = base_total / N_TOPICS * 100
    delta_overall = dwa_overall - base_overall
    print("-" * 42)
    print(
        f"  MEAN   {dwa_overall:>8.1f}%  {base_overall:>8.1f}%  {delta_overall:>+7.1f}%"
    )

    if dwa_overall > base_overall:
        print(f"\n*** DWA WINS *** (DWA {dwa_overall:.1f}% > Base {base_overall:.1f}%)")
    else:
        print(
            f"\n*** BASE WINS *** (Base {base_overall:.1f}% >= DWA {dwa_overall:.1f}%)"
        )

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

    return dwa_acc, base_acc


# ---------------------------------------------------------------------------
# Sample predictions
# ---------------------------------------------------------------------------
def show_sample_predictions(model, state, val_in, val_tgt):
    print(f"\n{'=' * 70}")
    print("SAMPLE PREDICTIONS: Token-by-Token Comparison")
    print(f"{'=' * 70}")

    shown = {t: 0 for t in range(N_TOPICS)}

    for i in range(val_in.shape[0]):
        out = model.apply(
            {"params": state.params},
            val_in[i],
            sharpness=8.0,
            deterministic=True,
        )
        preds_dwa = jnp.argmax(out["logits"], axis=-1)

        base_logits = model.apply(
            {"params": state.params},
            val_in[i],
            deterministic=True,
            method=model.base_only,
        )
        preds_base = jnp.argmax(base_logits, axis=-1)

        for b in range(val_in.shape[1]):
            first_token = int(val_in[i][b][0])
            topic = first_token - VOCAB_SIZE
            if 0 <= topic < N_TOPICS and shown[topic] < 2:
                inp = [int(t) for t in val_in[i][b][:12]]
                tgt = [int(t) for t in val_tgt[i][b][:12]]
                pred_dwa = [int(t) for t in preds_dwa[b][:12]]
                pred_base = [int(t) for t in preds_base[b][:12]]
                dwa_match = all(p == t for p, t in zip(pred_dwa, tgt))
                base_match = all(p == t for p, t in zip(pred_base, tgt))
                dwa_mark = "OK" if dwa_match else "XX"
                base_mark = "OK" if base_match else "XX"
                print(
                    f"\n  Topic {topic} (shift={TOPIC_SHIFTS[topic]}), "
                    f"sample {shown[topic] + 1}:"
                )
                print(f"    Input:    {inp}")
                print(f"    Expected: {tgt}")
                print(f"    DWA:      {pred_dwa}  [{dwa_mark}]")
                print(f"    Base:     {pred_base}  [{base_mark}]")
                shown[topic] += 1

            if all(shown[t] >= 2 for t in range(N_TOPICS)):
                return


# ---------------------------------------------------------------------------
# Pool analysis
# ---------------------------------------------------------------------------
def analyze_pool_usage(model, state, val_in, val_tgt):
    print(f"\n{'=' * 70}")
    print("POOL ANALYSIS: Topic-Vector Assignment")
    print(f"{'=' * 70}")

    topic_vectors = {t: [] for t in range(N_TOPICS)}
    all_unique = set()

    for i in range(val_in.shape[0]):
        out = model.apply(
            {"params": state.params},
            val_in[i],
            sharpness=8.0,
            deterministic=True,
        )
        weights = out["weights"]
        for b in range(val_in.shape[1]):
            sig_weights = np.array(weights[b])
            active = np.where(sig_weights > 1.0 / len(sig_weights))[0]
            all_unique.update(list(active))
            first_token = int(val_in[i][b][0])
            topic = first_token - VOCAB_SIZE
            if 0 <= topic < N_TOPICS:
                topic_vectors[topic].extend(list(active))

    pool_size = state.params["retriever"]["pool"].shape[0]
    print(
        f"  Unique vectors used: {len(all_unique)} / {pool_size} "
        f"({len(all_unique) / pool_size * 100:.1f}%)"
    )

    topic_sets = {}
    for t in range(N_TOPICS):
        if topic_vectors[t]:
            counts = Counter(topic_vectors[t])
            top5 = counts.most_common(5)
            top_ids = [v for v, _ in top5]
            unique_for_topic = len(set(topic_vectors[t]))
            topic_sets[t] = set(topic_vectors[t])
            print(
                f"  Topic {t} (shift={TOPIC_SHIFTS[t]:>2}): "
                f"{unique_for_topic} unique vectors, top-5: {top_ids}"
            )
        else:
            topic_sets[t] = set()
            print(f"  Topic {t} (shift={TOPIC_SHIFTS[t]:>2}): no vectors used")

    overlaps = []
    for t1 in range(N_TOPICS):
        for t2 in range(t1 + 1, N_TOPICS):
            if topic_sets[t1] and topic_sets[t2]:
                intersection = len(topic_sets[t1] & topic_sets[t2])
                union = len(topic_sets[t1] | topic_sets[t2])
                iou = intersection / max(union, 1)
                overlaps.append(iou)

    if overlaps:
        mean_iou = np.mean(overlaps)
        print(f"\n  Average IoU between topics: {mean_iou:.3f}")
        if mean_iou < 0.3:
            print("  -> LOW overlap: topics use DISTINCT pool vectors (GOOD)")
        elif mean_iou < 0.6:
            print("  -> MODERATE overlap: some shared vectors between topics")
        else:
            print("  -> HIGH overlap: topics share many vectors (pool not diverse)")

    gamma = float(
        state.params["assembler"]["gamma"][0]
        if state.params["assembler"]["gamma"].ndim > 0
        else state.params["assembler"]["gamma"]
    )
    print(f"  Gamma: {gamma:.4f}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    print("=" * 70)
    print("DWA v4: Context-Dependent Synthetic Data — DWA vs Base-Only Proof")
    print("=" * 70)
    print(f"  {N_TOPICS} topics, each with different shift transformation")
    print(
        f"  VOCAB_SIZE={VOCAB_SIZE}, BASE_VOCAB={BASE_VOCAB}, TOTAL={VOCAB_SIZE_TOTAL}"
    )
    print(f"  TOPIC_SHIFTS={TOPIC_SHIFTS}")
    print("  Same base tokens -> different outputs depending on topic marker")

    np_rng = np.random.RandomState(42)
    train_in, train_tgt = generate_context_data(500, np_rng)
    val_rng = np.random.RandomState(999)
    val_in, val_tgt = generate_context_data(50, val_rng)
    print(f"  Train: {train_in.shape[0]} batches, Val: {val_in.shape[0]} batches")

    config = make_config()
    state, model = train_model(config, train_in, train_tgt)

    evaluate_dwa_vs_base(model, state, val_in, val_tgt)

    show_sample_predictions(model, state, val_in, val_tgt)

    analyze_pool_usage(model, state, val_in, val_tgt)

    dwa_acc = compute_per_topic_accuracy(
        model, state.params, val_in, val_tgt, mode="dwa"
    )
    base_acc = compute_per_topic_accuracy(
        model, state.params, val_in, val_tgt, mode="base"
    )
    dwa_overall = sum(dwa_acc.values()) / N_TOPICS * 100
    base_overall = sum(base_acc.values()) / N_TOPICS * 100
    gamma = float(
        state.params["assembler"]["gamma"][0]
        if state.params["assembler"]["gamma"].ndim > 0
        else state.params["assembler"]["gamma"]
    )

    print(f"\n{'=' * 70}")
    print("FINAL SUMMARY")
    print(f"{'=' * 70}")
    print(f"  DWA overall accuracy:   {dwa_overall:.1f}%")
    print(f"  Base-only accuracy:     {base_overall:.1f}%")
    print(f"  Delta:                  {dwa_overall - base_overall:+.1f}%")
    print(f"  Gamma (residual scale): {gamma:.4f}")
    if dwa_overall > base_overall:
        print("  VERDICT: DWA WINS")
    else:
        print("  VERDICT: BASE WINS")


if __name__ == "__main__":
    main()
