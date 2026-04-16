from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from config import ExperimentConfig, TrainResult
from model import GAAE


class NegativeSampler:
    def __init__(self, edge_index: torch.LongTensor, num_nodes: int) -> None:
        self.num_nodes = num_nodes
        src = edge_index[0].cpu().numpy()
        dst = edge_index[1].cpu().numpy()
        edge_keys: set[int] = set()
        for u, v in zip(src.tolist(), dst.tolist()):
            if u == v:
                continue
            a, b = (u, v) if u < v else (v, u)
            edge_keys.add(a * num_nodes + b)
        self.edge_keys = edge_keys

    def sample(self, num_edges: int, device: torch.device) -> torch.LongTensor:
        max_unique_non_edges = self.num_nodes * (self.num_nodes - 1) // 2 - len(self.edge_keys)
        target = int(min(num_edges, max_unique_non_edges))
        if target <= 0:
            raise ValueError("No available non-edge pairs for negative sampling")

        us: list[int] = []
        vs: list[int] = []
        sampled_keys: set[int] = set()
        attempts = 0
        max_attempts = max(10_000, target * 50)
        while len(us) < target and attempts < max_attempts:
            attempts += 1
            u = np.random.randint(0, self.num_nodes)
            v = np.random.randint(0, self.num_nodes)
            if u == v:
                continue
            a, b = (u, v) if u < v else (v, u)
            key = a * self.num_nodes + b
            if key in self.edge_keys or key in sampled_keys:
                continue
            sampled_keys.add(key)
            us.append(int(u))
            vs.append(int(v))

        if len(us) < num_edges:
            raise RuntimeError("Negative sampling did not find enough non-edge pairs")

        candidates = torch.tensor([us, vs], dtype=torch.long, device=device)
        return candidates[:, :num_edges]


def _unique_positive_edges(edge_index: torch.LongTensor) -> torch.LongTensor:
    src, dst = edge_index
    mask = src < dst
    return torch.stack([src[mask], dst[mask]], dim=0)


def _standardize_features(x: np.ndarray, clip_value: float) -> np.ndarray:
    x = np.nan_to_num(x.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    mean = x.mean(axis=0, keepdims=True)
    std = x.std(axis=0, keepdims=True)
    std[std < 1e-6] = 1.0
    x = (x - mean) / std
    if clip_value > 0:
        x = np.clip(x, -clip_value, clip_value)
    return np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)


def train_gaae_for_class(
    class_features: np.ndarray,
    edge_index: torch.LongTensor,
    cfg: ExperimentConfig,
    run_name: str,
    checkpoint_path: str | None = None,
) -> TrainResult:
    device = torch.device(cfg.device)
    x = torch.tensor(
        _standardize_features(class_features, clip_value=cfg.feature_clip_value),
        dtype=torch.float32,
        device=device,
    )
    eidx = edge_index.to(device)

    model = GAAE(
        input_dim=x.shape[1],
        hidden_dim=cfg.hidden_dim,
        latent_dim=cfg.latent_dim,
        nheads=cfg.nheads,
        decode_heads=cfg.decode_heads,
        alpha=cfg.alpha,
        dropout=cfg.dropout,
        residual_mode=cfg.residual_mode,
        edge_decoder=cfg.edge_decoder,
        adaptive_loss=cfg.adaptive_loss,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate)
    pos_edges = _unique_positive_edges(eidx)
    sampler = NegativeSampler(eidx, num_nodes=x.shape[0])
    num_neg = int(max(1, pos_edges.shape[1] * cfg.neg_edge_ratio))
    train_loss = float("nan")

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        optimizer.zero_grad()

        z, x_recon = model(x, eidx)
        neg_edges = sampler.sample(num_edges=num_neg, device=device)

        pos_logits = model.edge_logits(z, pos_edges)
        neg_logits = model.edge_logits(z, neg_edges)
        struct_loss = (
            F.binary_cross_entropy_with_logits(pos_logits, torch.ones_like(pos_logits))
            + F.binary_cross_entropy_with_logits(neg_logits, torch.zeros_like(neg_logits))
        )
        feat_loss = F.mse_loss(x_recon, x)
        loss = model.weighted_loss(
            struct_loss=struct_loss,
            feat_loss=feat_loss,
            struct_w=cfg.struct_loss_weight,
            feat_w=cfg.feat_loss_weight,
        )

        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=cfg.grad_clip)
        optimizer.step()
        train_loss = float(loss.item())

        if epoch == 1 or epoch == cfg.epochs:
            print(
                f"[{run_name}] epoch={epoch:03d} total={train_loss:.4f} "
                f"struct={float(struct_loss.item()):.4f} feat={float(feat_loss.item()):.4f}"
            )

    model.eval()
    with torch.no_grad():
        z_eval, x_recon_eval = model(x, eidx)
        embeddings = z_eval.detach().cpu().numpy()
        per_gene_recon_mse = ((x_recon_eval - x) ** 2).mean(dim=1).detach().cpu().numpy().astype(np.float32)

    if checkpoint_path:
        ckpt = Path(checkpoint_path)
        ckpt.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "run_name": run_name,
                "train_loss": train_loss,
                "config": asdict(cfg),
                "model_state_dict": model.state_dict(),
            },
            ckpt,
        )

    return TrainResult(
        embeddings=embeddings,
        per_gene_recon_mse=per_gene_recon_mse,
        train_loss=train_loss,
    )


__all__ = [
    "NegativeSampler",
    "train_gaae_for_class",
]
