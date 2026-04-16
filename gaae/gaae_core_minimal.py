from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from config import ExperimentConfig, set_seed
from data_utils import (
    load_gene_labels,
    prepare_inputs,
    write_gene_scores,
)
from gene_selection import (
    parse_weight_grid,
    score_genes_weighted_recon_ttest,
    select_best_recon_weight_inner_cv,
)
from train import train_gaae_for_class


def run_cli(args: argparse.Namespace) -> None:
    set_seed(args.seed)

    prepared = prepare_inputs(
        expression_path=args.expression_path,
        clinical_path=args.clinical_path,
        network_path=args.network_path,
        apply_log1p=bool(args.apply_log1p),
    )

    outdir = Path(args.output_dir)
    outdir.mkdir(parents=True, exist_ok=True)

    cfg = ExperimentConfig(
        hidden_dim=args.hidden_dim,
        latent_dim=args.latent_dim,
        nheads=args.nheads,
        decode_heads=args.decode_heads,
        dropout=args.dropout,
        alpha=args.alpha,
        residual_mode=args.residual_mode,
        edge_decoder=args.edge_decoder,
        adaptive_loss=bool(args.adaptive_loss),
        learning_rate=args.learning_rate,
        epochs=args.epochs,
        grad_clip=args.grad_clip,
        struct_loss_weight=args.struct_loss_weight,
        feat_loss_weight=args.feat_loss_weight,
        neg_edge_ratio=args.neg_edge_ratio,
        feature_clip_value=args.feature_clip_value,
        device=args.device,
    )

    class0 = prepared.expr_gene_sample[:, prepared.sample_labels == 0]
    class1 = prepared.expr_gene_sample[:, prepared.sample_labels == 1]

    ckpt0 = str(outdir / "gaae_class0.pt") if args.save_checkpoints else None
    ckpt1 = str(outdir / "gaae_class1.pt") if args.save_checkpoints else None
    r0 = train_gaae_for_class(class0, prepared.edge_index, cfg, run_name="class0", checkpoint_path=ckpt0)
    r1 = train_gaae_for_class(class1, prepared.edge_index, cfg, run_name="class1", checkpoint_path=ckpt1)

    fixed_score, recon_norm, ttest_norm = score_genes_weighted_recon_ttest(
        recon_mse_class0=r0.per_gene_recon_mse,
        recon_mse_class1=r1.per_gene_recon_mse,
        expr_gene_sample=prepared.expr_gene_sample,
        sample_labels=prepared.sample_labels,
        w_recon=args.w_recon,
    )

    final_score = fixed_score.copy()
    final_weight = float(args.w_recon)
    selection_metric = "fixed"
    weight_rows: list[dict[str, float]] = []
    selected_weight_rows: list[dict[str, float]] = []
    gene_labels: np.ndarray | None = None

    if args.adaptive_weight:
        if not args.gene_label_file:
            raise ValueError("--adaptive-weight requires --gene-label-file")
        label_map, explicit_label = load_gene_labels(args.gene_label_file)
        if not explicit_label:
            raise ValueError("Adaptive weight selection requires a gene label file with both Gene and Label columns")
        gene_labels = np.zeros(len(prepared.genes), dtype=np.int64)
        for i, gene in enumerate(prepared.genes):
            gene_labels[i] = int(label_map.get(gene, 0))

        labeled_gene_idx = np.asarray([i for i, gene in enumerate(prepared.genes) if gene in label_map], dtype=np.int64)
        if labeled_gene_idx.size == 0:
            raise ValueError("No overlapping genes between the provided gene list and the expression matrix")
        if len(np.unique(gene_labels[labeled_gene_idx])) < 2:
            raise ValueError("Adaptive weight selection needs both positive and negative gene labels")

        final_weight, weight_rows, selected_weight_rows = select_best_recon_weight_inner_cv(
            recon_norm=recon_norm,
            ttest_norm=ttest_norm,
            gene_labels=gene_labels,
            labeled_gene_idx=labeled_gene_idx,
            candidate_weights=parse_weight_grid(args.weight_grid),
            default_weight=args.w_recon,
            n_splits=args.inner_splits,
            seed=args.seed,
        )
        final_score = final_weight * recon_norm + (1.0 - final_weight) * ttest_norm
        selection_metric = "adaptive_inner_val_AUPRC_mean_weight"
        del weight_rows
        del selected_weight_rows
    elif args.gene_label_file:
        label_map, _ = load_gene_labels(args.gene_label_file)
        gene_labels = np.zeros(len(prepared.genes), dtype=np.int64)
        for i, gene in enumerate(prepared.genes):
            gene_labels[i] = int(label_map.get(gene, 0))

    write_gene_scores(
        path=outdir / "gene_scores.csv",
        genes=prepared.genes,
        recon_norm=recon_norm,
        ttest_norm=ttest_norm,
        fixed_score=fixed_score,
        final_score=final_score,
        gene_labels=gene_labels,
    )
    (outdir / "run_config.json").write_text(
        json.dumps(
            {
                "args": vars(args),
                "experiment_config": asdict(cfg),
                "n_genes": len(prepared.genes),
                "n_samples": len(prepared.sample_ids),
                "class_counts": {
                    "0": int(np.sum(prepared.sample_labels == 0)),
                    "1": int(np.sum(prepared.sample_labels == 1)),
                },
                "sample_ids": prepared.sample_ids,
                "log1p_applied": bool(args.apply_log1p),
                "final_w_recon": final_weight,
                "selection_metric": selection_metric,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print(f"[done] wrote results to {outdir}")
    print(f"[done] final_w_recon={final_weight:.4f} ({selection_metric})")


def build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Core GAAE training and gene scoring on real data.")
    ap.add_argument("--expression-path", required=True)
    ap.add_argument("--clinical-path", required=True)
    ap.add_argument("--network-path", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--gene-label-file", default="")
    ap.add_argument("--adaptive-weight", action="store_true")
    ap.add_argument("--inner-splits", type=int, default=5)
    ap.add_argument("--weight-grid", default="0.0,0.2,0.4,0.6,0.8,1.0")
    ap.add_argument("--w-recon", type=float, default=0.4)

    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--learning-rate", type=float, default=5e-4)
    ap.add_argument("--hidden-dim", type=int, default=64)
    ap.add_argument("--latent-dim", type=int, default=32)
    ap.add_argument("--nheads", type=int, default=3)
    ap.add_argument("--decode-heads", type=int, default=1)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--alpha", type=float, default=0.2)
    ap.add_argument("--residual-mode", default="gated", choices=["none", "fixed", "gated"])
    ap.add_argument("--edge-decoder", default="bilinear", choices=["dot", "bilinear"])
    ap.add_argument("--grad-clip", type=float, default=5.0)
    ap.add_argument("--struct-loss-weight", type=float, default=0.7)
    ap.add_argument("--feat-loss-weight", type=float, default=0.3)
    ap.add_argument("--neg-edge-ratio", type=float, default=1.0)
    ap.add_argument("--feature-clip-value", type=float, default=8.0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--save-checkpoints", action="store_true")

    ap.add_argument("--adaptive-loss", action="store_true", default=True)
    ap.add_argument("--no-adaptive-loss", action="store_false", dest="adaptive_loss")
    ap.add_argument("--apply-log1p", action="store_true")
    return ap


def main() -> None:
    args = build_argparser().parse_args()
    run_cli(args)


if __name__ == "__main__":
    main()
