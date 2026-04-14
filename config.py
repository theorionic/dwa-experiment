"""Configuration for Dynamic Weight Assembly (DWA) experiment."""

from dataclasses import dataclass, field
from typing import Literal


@dataclass
class DWARetrieverConfig:
    """Multi-Aspect Sigmoid-Gated Retrieval configuration."""

    n_vectors: int = 512  # Pool size
    vector_dim: int = 2048  # D: vector dimension
    n_aspects: int = 2  # S: number of retrieval aspects
    aspect_dim: int = 64  # d_k: per-aspect projection dimension
    k_max: int = 8  # Maximum vectors to retrieve (top-k mode only)
    k_min: int = 4  # Minimum vectors always retrieved (prevents gate collapse)
    dynamic_fetch: bool = (
        False  # If True: use all pool vectors with continuous weights, no top-k
    )
    temperature: float = 1.0  # Softmax temperature for weights
    threshold_init: float = 0.3  # Initial sigmoid threshold
    sharpness_init: float = 1.0  # Initial sigmoid sharpness (annealed to ~10)
    load_balance_weight: float = 0.1  # Weight for utilization loss
    diversity_weight: float = 0.01  # Weight for key diversity loss


@dataclass
class DWAAssemblerConfig:
    """Factorized Assembly configuration."""

    d_a: int = 64  # Part A output dim (= middle layer input)
    d_b: int = 64  # Part B input dim (= middle layer output)
    rank_per_vector: int = 4  # r: assembly rank per vector (polysemantic slots)
    gamma_init: float = 0.01  # Residual scale (starts small, LoRA-style)
    gamma_min: float = 0.05  # Floor for gamma, prevents dynamic path collapse
    use_residual: bool = True  # Whether to use h_A + gamma * dynamic path


@dataclass
class DWABaseConfig:
    """Transformer configuration for Part A and Part B."""

    vocab_size: int = 2048
    d_model: int = 64  # d_model = d_a = d_b for this experiment
    n_heads: int = 4
    n_layers_a: int = 2  # Part A layers
    n_layers_b: int = 2  # Part B layers
    d_ff: int = 128  # Feed-forward dimension
    max_seq_len: int = 64
    dropout_rate: float = 0.0
    query_dim: int = 64  # d_z: query embedding dim for retrieval


@dataclass
class DWATrainConfig:
    """Training configuration."""

    learning_rate: float = 1e-4
    pool_learning_rate: float = 3e-5  # Slower for pool (knowledge accumulation)
    threshold_learning_rate: float = 1e-3  # Fast for threshold dynamics
    gamma_learning_rate: float = 1e-3  # Fast for residual scale
    warmup_steps: int = 200
    total_steps: int = 5000
    batch_size: int = 32

    # 3-phase schedule
    phase1_steps: int = 1000  # Fixed top-k, warmup
    phase2_steps: int = 2000  # Gate activation
    # phase3 = rest                # Sharpening

    sharpness_start: float = 1.0
    sharpness_mid: float = 5.0
    sharpness_end: float = 10.0

    # Auxiliary loss weights
    task_weight: float = 1.0
    util_weight: float = 0.1
    div_weight: float = 0.01
    norm_weight: float = 0.001
    sparse_weight: float = 0.01

    # Pool utilization EMA
    util_ema_decay: float = 0.99
    util_beta: float = 100.0


@dataclass
class DWAConfig:
    """Complete DWA configuration."""

    base: DWABaseConfig = field(default_factory=DWABaseConfig)
    retriever: DWARetrieverConfig = field(default_factory=DWARetrieverConfig)
    assembler: DWAAssemblerConfig = field(default_factory=DWAAssemblerConfig)
    train: DWATrainConfig = field(default_factory=DWATrainConfig)
    seed: int = 42

    def __post_init__(self):
        # Validate dimensions
        a = self.assembler
        r = self.assembler.rank_per_vector
        d_b = self.assembler.d_b
        d_a = self.assembler.d_a
        D = self.retriever.vector_dim

        d_u = d_b * r  # Left factor: d_B × r
        d_v = r * d_a  # Right factor: r × d_A
        d_bias = d_b  # Per-vector bias
        d_used = d_u + d_v + d_bias

        assert D >= d_used, (
            f"Vector dim D={D} too small for d_B={d_b}, d_A={d_a}, r={r}. "
            f"Need at least {d_used} dims, have {D}. "
            f"Remaining {D - d_used} dims used as key space."
        )

        assert self.base.d_model == d_a == d_b, (
            f"For simplicity, d_model={self.base.d_model} must equal d_a={d_a} and d_b={d_b}"
        )

        if not self.retriever.dynamic_fetch:
            assert self.retriever.k_max * r >= d_a, (
                f"Effective rank k_max×r = {self.retriever.k_max * r} < d_a={d_a}. "
                f"Assembled matrix may not reach full rank. Consider increasing k_max or r."
            )
