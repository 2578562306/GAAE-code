from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import torch

from config import PreparedInputs


def _detect_delimiter(path: str | Path) -> str:
    p = Path(path)
    if p.suffix.lower() == ".tsv":
        return "\t"
    with p.open("r", encoding="utf-8", newline="") as f:
        first_line = f.readline()
    return "\t" if "\t" in first_line else ","


def load_expression_matrix(path: str | Path) -> tuple[list[str], list[str], np.ndarray]:
    p = Path(path)
    with p.open("r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        sample_ids = [str(x) for x in header[1:]]
        genes: list[str] = []
        rows: list[list[float]] = []
        for row in reader:
            if not row:
                continue
            genes.append(str(row[0]))
            rows.append([float(x) for x in row[1:]])
    expr = np.asarray(rows, dtype=np.float32)
    return genes, sample_ids, expr


def load_sample_labels(path: str | Path) -> dict[str, int]:
    p = Path(path)
    with p.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter=_detect_delimiter(p))
        if reader.fieldnames is None:
            raise ValueError(f"Empty clinical file: {p}")
        if "Sample" not in reader.fieldnames or "Label" not in reader.fieldnames:
            raise ValueError(f"Clinical file must contain Sample and Label columns: {p}")
        out: dict[str, int] = {}
        for row in reader:
            out[str(row["Sample"])] = int(row["Label"])
    return out


def load_gene_labels(path: str | Path) -> tuple[dict[str, int], bool]:
    p = Path(path)
    with p.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter=_detect_delimiter(p))
        if reader.fieldnames is None:
            raise ValueError(f"Empty gene label file: {p}")
        fieldnames = [str(x) for x in reader.fieldnames]
        gene_col = None
        for candidate in ["Gene", "gene", "Hugo_Symbol", "symbol"]:
            if candidate in fieldnames:
                gene_col = candidate
                break
        if gene_col is None:
            gene_col = fieldnames[0]

        explicit_label = "Label" in fieldnames
        out: dict[str, int] = {}
        for row in reader:
            gene = str(row[gene_col]).strip()
            if not gene:
                continue
            out[gene] = int(row["Label"]) if explicit_label else 1
    return out, explicit_label


def build_edge_index(network_path: str | Path, gene_to_idx: dict[str, int]) -> torch.LongTensor:
    p = Path(network_path)
    with p.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter=_detect_delimiter(p))
        if reader.fieldnames is None:
            raise ValueError(f"Empty network file: {p}")
        if "Gene1" not in reader.fieldnames or "Gene2" not in reader.fieldnames:
            raise ValueError(f"Network file must contain Gene1 and Gene2 columns: {p}")

        src: list[int] = []
        dst: list[int] = []
        seen: set[tuple[int, int]] = set()

        for row in reader:
            g1 = str(row["Gene1"])
            g2 = str(row["Gene2"])
            if g1 not in gene_to_idx or g2 not in gene_to_idx:
                continue
            u = gene_to_idx[g1]
            v = gene_to_idx[g2]
            if u == v:
                continue
            if (u, v) not in seen:
                src.append(u)
                dst.append(v)
                seen.add((u, v))
            if (v, u) not in seen:
                src.append(v)
                dst.append(u)
                seen.add((v, u))

    for i in range(len(gene_to_idx)):
        src.append(i)
        dst.append(i)

    return torch.tensor([src, dst], dtype=torch.long)


def load_network_gene_set(network_path: str | Path) -> set[str]:
    p = Path(network_path)
    out: set[str] = set()
    with p.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter=_detect_delimiter(p))
        if reader.fieldnames is None:
            raise ValueError(f"Empty network file: {p}")
        if "Gene1" not in reader.fieldnames or "Gene2" not in reader.fieldnames:
            raise ValueError(f"Network file must contain Gene1 and Gene2 columns: {p}")
        for row in reader:
            out.add(str(row["Gene1"]))
            out.add(str(row["Gene2"]))
    return out


def prepare_inputs(
    expression_path: str,
    clinical_path: str,
    network_path: str,
    apply_log1p: bool = False,
) -> PreparedInputs:
    genes, sample_ids, expr = load_expression_matrix(expression_path)
    expr = np.nan_to_num(expr, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    if apply_log1p:
        expr = np.log1p(np.clip(expr, a_min=0.0, a_max=None)).astype(np.float32)
        print("[prepare] applied explicit log1p transform to expression matrix")

    sample_label_map = load_sample_labels(clinical_path)
    keep = [i for i, sid in enumerate(sample_ids) if sid in sample_label_map]
    if not keep:
        raise ValueError("No overlapping samples between expression and clinical tables")

    aligned_sample_ids = [sample_ids[i] for i in keep]
    sample_labels = np.asarray([sample_label_map[sid] for sid in aligned_sample_ids], dtype=np.int64)
    expr_gene_sample = expr[:, keep]
    if len(np.unique(sample_labels)) < 2:
        raise ValueError("Sample labels must contain both classes 0 and 1")

    network_genes = load_network_gene_set(network_path)
    overlap_idx = [i for i, gene in enumerate(genes) if gene in network_genes]
    if not overlap_idx:
        raise ValueError("No overlapping genes between the expression matrix and the network")
    genes = [genes[i] for i in overlap_idx]
    expr_gene_sample = expr_gene_sample[overlap_idx, :]

    gene_to_idx = {gene: idx for idx, gene in enumerate(genes)}
    edge_index = build_edge_index(network_path, gene_to_idx)
    return PreparedInputs(
        genes=genes,
        sample_ids=aligned_sample_ids,
        sample_labels=sample_labels,
        expr_gene_sample=expr_gene_sample,
        edge_index=edge_index,
    )


def write_gene_scores(
    path: str | Path,
    genes: list[str],
    recon_norm: np.ndarray,
    ttest_norm: np.ndarray,
    fixed_score: np.ndarray,
    final_score: np.ndarray,
    gene_labels: np.ndarray | None = None,
) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        header = ["gene", "recon_diff_norm", "ttest_sig_norm", "fixed_score", "final_score"]
        if gene_labels is not None:
            header.append("gene_label")
        writer.writerow(header)
        for i, gene in enumerate(genes):
            row = [gene, float(recon_norm[i]), float(ttest_norm[i]), float(fixed_score[i]), float(final_score[i])]
            if gene_labels is not None:
                row.append(int(gene_labels[i]))
            writer.writerow(row)


def write_weight_metrics(path: str | Path, rows: list[dict[str, float]]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["inner_fold", "w_recon", "val_auprc", "val_auroc", "selected"])
        for row in rows:
            writer.writerow(
                [
                    int(row["inner_fold"]),
                    float(row["w_recon"]),
                    float(row["val_auprc"]),
                    float(row["val_auroc"]),
                    int(row["selected"]),
                ]
            )


__all__ = [
    "build_edge_index",
    "load_expression_matrix",
    "load_gene_labels",
    "load_network_gene_set",
    "load_sample_labels",
    "prepare_inputs",
    "write_gene_scores",
    "write_weight_metrics",
]
