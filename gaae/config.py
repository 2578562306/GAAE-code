from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np
import torch


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@dataclass
class ExperimentConfig:
    hidden_dim: int = 64
    latent_dim: int = 32
    nheads: int = 3
    decode_heads: int = 1
    dropout: float = 0.05
    alpha: float = 0.2
    residual_mode: str = "gated"
    edge_decoder: str = "bilinear"
    adaptive_loss: bool = True
    learning_rate: float = 5e-4
    epochs: int = 40
    grad_clip: float = 5.0
    struct_loss_weight: float = 0.7
    feat_loss_weight: float = 0.3
    neg_edge_ratio: float = 1.0
    feature_clip_value: float = 8.0
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


@dataclass
class TrainResult:
    embeddings: np.ndarray
    per_gene_recon_mse: np.ndarray
    train_loss: float


@dataclass
class PreparedInputs:
    genes: list[str]
    sample_ids: list[str]
    sample_labels: np.ndarray
    expr_gene_sample: np.ndarray
    edge_index: torch.LongTensor


__all__ = [
    "ExperimentConfig",
    "PreparedInputs",
    "TrainResult",
    "set_seed",
]
