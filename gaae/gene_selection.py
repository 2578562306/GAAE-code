from __future__ import annotations

import math

import numpy as np
from scipy.stats import ttest_ind
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold


def normalize01(values: np.ndarray) -> np.ndarray:
    x = np.nan_to_num(values.astype(np.float64, copy=False), nan=0.0, posinf=0.0, neginf=0.0)
    vmax = float(np.max(x)) if x.size > 0 else 0.0
    if vmax > 1e-8:
        x = x / vmax
    return x


def score_genes_by_recon_diff(
    recon_mse_class0: np.ndarray,
    recon_mse_class1: np.ndarray,
) -> np.ndarray:
    if recon_mse_class0.shape != recon_mse_class1.shape:
        raise ValueError("Reconstruction score arrays must have the same shape")
    return np.abs(recon_mse_class0 - recon_mse_class1)


def compute_ttest_signal(
    expr_gene_sample: np.ndarray,
    sample_labels: np.ndarray,
    max_log_p: float = 12.0,
) -> np.ndarray:
    mask0 = sample_labels == 0
    mask1 = sample_labels == 1
    signal = np.zeros(expr_gene_sample.shape[0], dtype=np.float64)
    if int(np.sum(mask0)) <= 1 or int(np.sum(mask1)) <= 1:
        return signal
    for i in range(expr_gene_sample.shape[0]):
        _, p = ttest_ind(expr_gene_sample[i, mask0], expr_gene_sample[i, mask1], equal_var=False)
        if np.isfinite(p) and p > 0:
            signal[i] = min(-math.log10(float(p)), max_log_p)
    return signal


def score_genes_weighted_recon_ttest(
    recon_mse_class0: np.ndarray,
    recon_mse_class1: np.ndarray,
    expr_gene_sample: np.ndarray,
    sample_labels: np.ndarray,
    w_recon: float = 0.4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    recon_diff = score_genes_by_recon_diff(recon_mse_class0, recon_mse_class1)
    recon_norm = normalize01(recon_diff)
    ttest_norm = normalize01(compute_ttest_signal(expr_gene_sample, sample_labels))
    wr = float(np.clip(w_recon, 0.0, 1.0))
    score = wr * recon_norm + (1.0 - wr) * ttest_norm
    return score.astype(np.float64), recon_norm.astype(np.float64), ttest_norm.astype(np.float64)


def metric_pair(y_true: np.ndarray, score: np.ndarray) -> tuple[float, float]:
    if len(np.unique(y_true)) < 2:
        return float("nan"), float("nan")
    auprc = float(average_precision_score(y_true, score))
    auroc = float(roc_auc_score(y_true, score))
    return auprc, auroc


def select_best_recon_weight_inner_cv(
    recon_norm: np.ndarray,
    ttest_norm: np.ndarray,
    gene_labels: np.ndarray,
    labeled_gene_idx: np.ndarray,
    candidate_weights: list[float],
    default_weight: float = 0.4,
    n_splits: int = 5,
    seed: int = 42,
) -> tuple[float, list[dict[str, float]], list[dict[str, float]]]:
    idx = np.asarray(labeled_gene_idx, dtype=np.int64)
    y = gene_labels[idx]
    class_counts = np.bincount(y.astype(np.int64), minlength=2)
    max_splits = int(np.min(class_counts[class_counts > 0])) if np.any(class_counts > 0) else 0
    if max_splits < 2:
        raise ValueError("Adaptive weight selection requires at least two labeled genes in each class")

    n_splits = max(2, min(int(n_splits), max_splits))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    candidate_weights = sorted(set(float(np.clip(x, 0.0, 1.0)) for x in candidate_weights))

    fold_rows: list[dict[str, float]] = []
    selected_rows: list[dict[str, float]] = []

    for fold_id, (_, val_pos) in enumerate(skf.split(np.zeros(idx.shape[0], dtype=np.int64), y), start=1):
        val_idx = idx[val_pos]
        best_weight = float(default_weight)
        best_auprc = -1.0

        for w in candidate_weights:
            score = w * recon_norm + (1.0 - w) * ttest_norm
            auprc, auroc = metric_pair(gene_labels[val_idx], score[val_idx])
            current = -1.0 if np.isnan(auprc) else float(auprc)
            is_selected = 0
            if current > best_auprc + 1e-12:
                best_auprc = current
                best_weight = w
            elif abs(current - best_auprc) <= 1e-12:
                if abs(w - default_weight) < abs(best_weight - default_weight):
                    best_weight = w
            fold_rows.append(
                {
                    "inner_fold": float(fold_id),
                    "w_recon": float(w),
                    "val_auprc": float(auprc),
                    "val_auroc": float(auroc),
                    "selected": float(is_selected),
                }
            )

        selected_rows.append(
            {
                "inner_fold": float(fold_id),
                "selected_w_recon": float(best_weight),
                "selected_val_auprc": float(best_auprc),
            }
        )
        for row in reversed(fold_rows):
            if int(row["inner_fold"]) == fold_id and abs(row["w_recon"] - best_weight) <= 1e-12:
                row["selected"] = 1.0
                break

    final_weight = float(np.mean([row["selected_w_recon"] for row in selected_rows]))
    return final_weight, fold_rows, selected_rows


def parse_weight_grid(raw: str) -> list[float]:
    out: list[float] = []
    for token in str(raw).split(","):
        token = token.strip()
        if not token:
            continue
        try:
            out.append(float(np.clip(float(token), 0.0, 1.0)))
        except ValueError:
            continue
    if not out:
        out = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    return sorted(set(out))


__all__ = [
    "compute_ttest_signal",
    "metric_pair",
    "normalize01",
    "parse_weight_grid",
    "score_genes_by_recon_diff",
    "score_genes_weighted_recon_ttest",
    "select_best_recon_weight_inner_cv",
]
