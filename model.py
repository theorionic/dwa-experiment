"""Dynamic Weight Assembly model — Part A, Part B, Retrieval, Assembly."""

import jax
import jax.numpy as jnp
import flax.linen as nn
from typing import Tuple, Dict

from dwa_experiment.config import DWAConfig


class TransformerBlock(nn.Module):
    config: DWAConfig

    def setup(self):
        c = self.config.base
        self.ln1 = nn.LayerNorm()
        self.ln2 = nn.LayerNorm()
        self.attn = nn.MultiHeadDotProductAttention(
            num_heads=c.n_heads,
            qkv_features=c.d_model,
            dropout_rate=c.dropout_rate,
        )
        self.ff = nn.Sequential(
            [
                nn.Dense(c.d_ff),
                nn.gelu,
                nn.Dense(c.d_model),
            ]
        )
        self.drop = nn.Dropout(c.dropout_rate)

    def __call__(self, x, mask=None, deterministic=False):
        x = x + self.drop(
            self.attn(self.ln1(x), self.ln1(x), mask=mask, deterministic=deterministic),
            deterministic=deterministic,
        )
        x = x + self.drop(self.ff(self.ln2(x)), deterministic=deterministic)
        return x


class PartA(nn.Module):
    """Front transformer: input → (query z, hidden states h_A)."""

    config: DWAConfig

    def setup(self):
        c = self.config.base
        self.token_embed = nn.Embed(num_embeddings=c.vocab_size, features=c.d_model)
        self.pos_embed = nn.Embed(num_embeddings=c.max_seq_len, features=c.d_model)
        self.layers = [TransformerBlock(self.config) for _ in range(c.n_layers_a)]
        self.ln_f = nn.LayerNorm()
        self.query_proj = nn.Dense(c.query_dim, use_bias=False)

    def __call__(self, input_ids, deterministic=False):
        seq_len = input_ids.shape[1]
        x = self.token_embed(input_ids) + self.pos_embed(jnp.arange(seq_len)[None, :])
        mask = nn.make_causal_mask(input_ids, dtype=jnp.float32)
        for layer in self.layers:
            x = layer(x, mask=mask, deterministic=deterministic)
        h_A = self.ln_f(x)  # [batch, seq, d_model]
        z = self.query_proj(
            h_A[:, 0, :]
        )  # [batch, query_dim] — first-position query (topic marker)
        return z, h_A


class PartB(nn.Module):
    """Back transformer: h_mid → logits."""

    config: DWAConfig

    def setup(self):
        c = self.config.base
        self.layers = [TransformerBlock(self.config) for _ in range(c.n_layers_b)]
        self.ln_f = nn.LayerNorm()
        self.output_proj = nn.Dense(c.vocab_size, use_bias=False)

    def __call__(self, h_mid, deterministic=False):
        x = h_mid
        for layer in self.layers:
            x = layer(x, deterministic=deterministic)
        x = self.ln_f(x)
        return self.output_proj(x)


class MultiAspectRetriever(nn.Module):
    """Multi-Aspect Sigmoid-Gated Retrieval from vector pool."""

    config: DWAConfig

    def setup(self):
        c = self.config
        r = c.retriever
        d_z = c.base.query_dim
        D = r.vector_dim

        self.key_projs = [
            nn.Dense(r.aspect_dim, use_bias=False, name=f"key_proj_{s}")
            for s in range(r.n_aspects)
        ]
        self.query_projs = [
            nn.Dense(r.aspect_dim, use_bias=False, name=f"query_proj_{s}")
            for s in range(r.n_aspects)
        ]
        self.aspect_w = self.param("aspect_w", nn.initializers.zeros, (r.n_aspects,))
        self.threshold = self.param(
            "threshold", nn.initializers.constant(r.threshold_init), ()
        )
        self.pool = self.param(
            "pool", nn.initializers.xavier_uniform(), (r.n_vectors, D)
        )

    def __call__(self, z, sharpness, deterministic=False):
        cfg = self.config.retriever
        pool = self.pool
        S = cfg.n_aspects

        aspect_weights = jax.nn.softmax(self.aspect_w)

        all_sims = jnp.zeros((z.shape[0], pool.shape[0]))
        for s in range(S):
            q = self.query_projs[s](z)
            k_vec = self.key_projs[s](pool)
            q_norm = q / (jnp.linalg.norm(q, axis=-1, keepdims=True) + 1e-8)
            k_norm = k_vec / (jnp.linalg.norm(k_vec, axis=-1, keepdims=True) + 1e-8)
            sim_s = jnp.einsum("bd,nd->bn", q_norm, k_norm)
            all_sims = all_sims + aspect_weights[s] * sim_s

        tau = jnp.clip(self.threshold, -0.5, 0.8)
        gates = jax.nn.sigmoid(sharpness * (all_sims - tau))

        if cfg.dynamic_fetch:
            attn_logits = all_sims / max(cfg.temperature, 0.5)
            attn_weights = jax.nn.softmax(attn_logits, axis=-1)
            active_mask = (gates > 0.01).astype(jnp.float32)
            weights_masked = attn_weights * active_mask
            weights_masked = weights_masked / (
                jnp.sum(weights_masked, axis=-1, keepdims=True) + 1e-8
            )
            eff_k = jnp.sum(active_mask, axis=-1).astype(jnp.float32)
            aux = {
                "n_retrieved_mean": jnp.mean(jnp.sum(gates, axis=-1)),
                "effective_k_mean": jnp.mean(eff_k),
                "threshold": self.threshold[0]
                if self.threshold.ndim > 0
                else self.threshold,
                "gate_entropy": -jnp.sum(
                    attn_weights * jnp.log(attn_weights + 1e-8), axis=-1
                ).mean(),
            }
            return pool, weights_masked, None, aux

        k_min = getattr(cfg, "k_min", 2)
        top_k_idx = jnp.argsort(-gates, axis=-1)[:, :k_min]
        min_gates = (
            jnp.zeros_like(gates)
            .at[jnp.arange(gates.shape[0])[:, None], top_k_idx]
            .set(1.0)
        )
        gates = jnp.maximum(gates, min_gates)

        raw_w = gates * jnp.exp(all_sims / cfg.temperature)
        total_w = jnp.sum(raw_w, axis=-1, keepdims=True) + 1e-8
        weights_all = raw_w / total_w

        k = cfg.k_max
        top_idx = jnp.argsort(-weights_all, axis=-1)[:, :k]
        top_w = jnp.take_along_axis(weights_all, top_idx, axis=-1)
        top_w = top_w / (jnp.sum(top_w, axis=-1, keepdims=True) + 1e-8)
        retrieved = pool[top_idx]

        aux = {
            "n_retrieved_mean": jnp.mean(jnp.sum(gates, axis=-1)),
            "threshold": self.threshold[0]
            if self.threshold.ndim > 0
            else self.threshold,
            "gate_entropy": -jnp.sum(
                weights_all * jnp.log(weights_all + 1e-8), axis=-1
            ).mean(),
        }
        return retrieved, top_w, top_idx, aux


class WeightAssembler(nn.Module):
    """Factorized U/V/b assembly from retrieved vectors."""

    config: DWAConfig

    def setup(self):
        a = self.config.assembler
        self.W_base = self.param(
            "W_base", nn.initializers.normal(stddev=0.01), (a.d_b, a.d_a)
        )
        self.b_base = self.param("b_base", nn.initializers.zeros, (a.d_b,))
        self.gamma = self.param("gamma", nn.initializers.constant(a.gamma_init), ())
        self.ln_mid = nn.LayerNorm()

    def __call__(self, h_A, retrieved_or_pool, weights, dynamic_fetch=False):
        a = self.config.assembler
        r = a.rank_per_vector
        d_b, d_a = a.d_b, a.d_a

        d_U = d_b * r
        d_V = r * d_a
        d_bias = d_b

        if dynamic_fetch:
            pool = retrieved_or_pool  # [N, D]
            alpha = weights  # [batch, N]

            U_pool = pool[:, :d_U].reshape(pool.shape[0], d_b, r)
            V_pool = pool[:, d_U : d_U + d_V].reshape(pool.shape[0], r, d_a)
            b_pool = pool[:, d_U + d_V : d_U + d_V + d_bias]  # [N, d_B]

            M_all = jnp.einsum("nir,nra->nia", U_pool, V_pool)
            W_dynamic = jnp.einsum("bn,nia->bia", alpha, M_all)
            b_dynamic = jnp.einsum("bn,nd->bd", alpha, b_pool)
        else:
            U = retrieved_or_pool[:, :, :d_U].reshape(
                -1, retrieved_or_pool.shape[1], d_b, r
            )
            V = retrieved_or_pool[:, :, d_U : d_U + d_V].reshape(
                -1, retrieved_or_pool.shape[1], r, d_a
            )
            b_vecs = retrieved_or_pool[:, :, d_U + d_V : d_U + d_V + d_bias]

            alpha = weights[:, :, None, None]
            M_i = jnp.einsum("bkir,bkra->bkia", U, V)
            W_dynamic = jnp.sum(alpha * M_i, axis=1)
            b_dynamic = jnp.sum(weights[:, :, None] * b_vecs, axis=1)

        W_total = self.W_base[None] + W_dynamic
        b_total = self.b_base[None] + b_dynamic

        gamma = jnp.maximum(
            jnp.abs(self.gamma[0] if self.gamma.ndim > 0 else self.gamma),
            self.config.assembler.gamma_min,
        )
        h_dyn = jnp.einsum("bsa,bia->bsi", h_A, W_dynamic)
        h_mid = self.ln_mid(h_A + gamma * h_dyn + b_total[:, None, :])

        return h_mid


class DWAModel(nn.Module):
    """Full Dynamic Weight Assembly model."""

    config: DWAConfig

    def setup(self):
        self.part_a = PartA(self.config, name="part_a")
        self.part_b = PartB(self.config, name="part_b")
        self.retriever = MultiAspectRetriever(self.config, name="retriever")
        self.assembler = WeightAssembler(self.config, name="assembler")

    def __call__(self, input_ids, sharpness=1.0, deterministic=False):
        z, h_A = self.part_a(input_ids, deterministic=deterministic)
        dynamic = self.config.retriever.dynamic_fetch
        retrieved_or_pool, weights, indices, aux = self.retriever(
            z, sharpness, deterministic=deterministic
        )
        h_mid = self.assembler(h_A, retrieved_or_pool, weights, dynamic_fetch=dynamic)
        logits = self.part_b(h_mid, deterministic=deterministic)
        gamma_raw = self.assembler.gamma
        gamma_eff = jnp.maximum(
            jnp.abs(gamma_raw[0] if gamma_raw.ndim > 0 else gamma_raw),
            self.config.assembler.gamma_min,
        )
        return {
            "logits": logits,
            "weights": weights,
            "indices": indices,
            "n_retrieved_mean": aux["n_retrieved_mean"],
            "effective_k_mean": aux.get("effective_k_mean", aux["n_retrieved_mean"]),
            "gate_entropy": aux["gate_entropy"],
            "threshold": aux["threshold"],
            "h_mid_norm": jnp.linalg.norm(h_mid, axis=-1).mean(),
            "gamma_effective": gamma_eff,
        }

    @nn.compact
    def base_only(self, input_ids, deterministic=False):
        z, h_A = self.part_a(input_ids, deterministic=deterministic)
        logits = self.part_b(h_A, deterministic=deterministic)
        return logits
