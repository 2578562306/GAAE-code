# Minimal GAAE Core Release

This folder is a compact, publication-faithful release of the core method only.

It contains:

- the `GAAE` model
- dual-channel training for class 0 and class 1
- gene scoring with `recon_diff + Welch t`
- weighted fusion with `w_recon * recon_diff + (1 - w_recon) * ttest`
- optional adaptive selection of `w_recon` using inner-fold validation when an explicit gene label file is provided

It does not contain supplementary analyses, figure scripts, batch benchmark pipelines, or manuscript-only plotting code.
It also does not contain any code for selecting or reporting the "best" finished experiment after the fact. The public release keeps the core training and scoring path only.

## Files

- `gaae_core_minimal.py`: thin CLI entry point for running the release
- `config.py`: experiment configuration and shared dataclasses
- `model.py`: core GAAE model definition
- `train.py`: dual-channel training code
- `gene_selection.py`: `recon_diff`, Welch t-signal, and adaptive weighting
- `data_utils.py`: data loading, alignment, and output writers
- `requirements.txt`: minimal Python dependencies

## Included Runnable Real Subset

The folder `runnable_real_subset_luad/` contains:

- `expression_data_subset.csv`: real LUAD expression data subset
- `clinical_data_subset.csv`: matching real sample labels
- `network_data.csv`: network file used for runnable training

Current subset size:

- `100` samples total
- `50` samples in class `0`
- `50` samples in class `1`

## Distribution Scope

- This repository includes only a runnable real-data subset for training and workflow inspection.
- The complete dataset is intentionally not redistributed with this repository.
- If full-data experiments are needed, the complete public data should be obtained from the original public sources and prepared separately.

## Environment

Install dependencies:

```bash
pip install -r requirements.txt
```

Input preprocessing used by this release:

- optional explicit `log1p` transform via `--apply-log1p`
- per-gene standardization within each class-specific training run
- feature clipping controlled by `--feature-clip-value`

## Train On The Runnable Real Subset

Run fixed-weight training and scoring:

```bash
python gaae_core_minimal.py \
  --expression-path runnable_real_subset_luad/expression_data_subset.csv \
  --clinical-path runnable_real_subset_luad/clinical_data_subset.csv \
  --network-path runnable_real_subset_luad/network_data.csv \
  --output-dir outputs/luad_subset_fixed \
  --apply-log1p \
  --epochs 40 \
  --w-recon 0.4 \
  --save-checkpoints
```

Adaptive weight selection is implemented for manuscript-style evaluation, but it should be used only with an explicit gene label table that contains both positive and negative labels. The lightweight LUAD subset included here does not ship with that full evaluation label file.

If you have a rigorously constructed gene label file, the adaptive command is:

```bash
python gaae_core_minimal.py \
  --expression-path runnable_real_subset_luad/expression_data_subset.csv \
  --clinical-path runnable_real_subset_luad/clinical_data_subset.csv \
  --network-path runnable_real_subset_luad/network_data.csv \
  --gene-label-file your_gene_labels.csv \
  --adaptive-weight \
  --inner-splits 5 \
  --output-dir outputs/luad_subset_adaptive \
  --apply-log1p \
  --epochs 40 \
  --w-recon 0.4 \
  --save-checkpoints
```

## Outputs

The training script writes:

- `gene_scores.csv`
- `run_config.json`
- `gaae_class0.pt` and `gaae_class1.pt` when checkpoint saving is enabled

## Notes

- This package is meant to expose the real core algorithm clearly, not the full paper workflow.
- The included real subset is for runnable training and method inspection, not for reproducing the full manuscript results.
- By default, the repository is distributed with the runnable subset only, not the complete expression and clinical collection.
- For consistency with the manuscript, adaptive weight selection in this package uses inner-fold validation and averages the selected weights across inner folds.
- The core files are intentionally kept as separate `model.py`, `train.py`, `gene_selection.py`, and `data_utils.py` modules so the release reads like an extracted research code core rather than a synthetic demo.
- This release is designed to show the actual model, the actual dual-channel training flow, and the actual scoring logic used in the study, while leaving out supplementary orchestration and plotting code.
- On GPU servers, use the PyTorch build that matches the CUDA version on that machine.
