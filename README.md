# RobustCD

**Paired Robustness Evaluation for Bitemporal Remote Sensing Change Detection**

RobustCD accompanies the manuscript *Input-Wise Robustness in Bitemporal Remote Sensing Change Detection*. It tests how much accuracy a single-date check can miss by comparing the same disturbance applied separately to the archive image and the recent image.

The main comparison covers 11 detector–dataset configurations, seven simulated degradations and three severity levels (231 paired conditions). You can recompute the reported statistics from derived measurements on a CPU, [score your own predictions](#evaluate-your-own-predictions), or [connect a detector](#optional-model-adapter). The statistical replay does not train models or rerun inference on the original imagery.

## Quick start

Download **Source code (zip)** from [Releases](https://github.com/L-lucky/RobustCD/releases) for a tagged version, or use **Code → Download ZIP** for the current branch. Extract the archive and open a terminal in the directory containing `reproduce.py` and `data/`.

Use Python 3.10+ and NumPy (tested with Python 3.12 and NumPy 1.26.4). After installation, the statistical replay runs offline without a GPU.

```bash
python -m pip install -r requirements.txt
python reproduce.py
```

The script checks the SHA-256 digests of 18 files in `data/`, writes 16 CSVs to `outputs/` and checks selected results against `data/paper_cells.csv`. Rerunning replaces the generated CSVs. Use `python verify.py` to check existing outputs without recomputing them. Do not use `python -O`: some checks rely on assertions. If a checksum fails, restore the original data files, including their line endings.

Expected last lines:

```text
693 reference checks passed at printed precision.
Replay completed. See outputs/.
```

The reference file contains selected numeric cells and ratios extracted from the manuscript. It is used for comparison, never to compute the estimates. Decimal checks allow half a unit of the last printed place plus 1e-8 for source rounding; integers and ratios must match exactly. The checks span Tables I–XIII, not every cell, figure or statement.

## Citation

Guoqing Zhou, Daokai Li, Le Wu, Xiang Zhong, Shenghai Guang, and Guanqi Zhang. “Input-Wise Robustness in Bitemporal Remote Sensing Change Detection.” Unpublished manuscript.

Please cite the manuscript and record the software tag (e.g., `v1.0.0`) or commit hash you used. [CITATION.cff](CITATION.cff) distinguishes the software contributors from the manuscript authors.

## License and data

The original Python code is available under the [MIT License](LICENSE). This license does not cover the derived measurements in `data/`, the manuscript, or third-party materials. The measurements are supplied for statistical replay. For other uses requiring permission, contact the rights holders. The repository does not redistribute source imagery, trained weights or detector implementations.

## What is reproduced?

| Tables | Derived inputs in data/ | Outputs and scope |
|---|---|---|
| I–III | config.csv, counts.csv | I_clean, II_families, III_summary, pairs and selection. Recomputed from pooled confusion counts. |
| IV–VI | attacks.csv | attacks: mean losses, date gaps and fidelity metrics from 96 run records. PGD_bs8 is the separate WHU batch-size check. Continuous trajectory below. |
| VI–VII | windows.csv, trajectory.csv | VII_trajectory: repeated attack steps on the same WHU windows, grid offsets, omitted quadrants and half-mosaics. Min/max are seed ranges, not confidence intervals. |
| VIII | swap.csv, training.csv, order_index.csv, order.npz | swap, training and VIII_order. For identical inputs, Table VIII reports pixel flip rates and their difference (slot 2 minus slot 1) to four decimal places. The CSV retains full precision; undefined clean and loss entries are NaN. Severe haze and local displacement use paired scene intervals. |
| IX | linkage.csv | IX_linkage: Spearman and partial Spearman correlations use all 935 change-present pairs per model. Partial correlations control for change fraction and clean F1. Date-selection accuracy excludes absolute gaps at or below 1e-12, leaving 918 pairs for ChangeFormer and 765 for ChangeMamba-Tiny. |
| X | matched.csv, exchange.csv | X_fusion: means, sample SD and paired changes; console checks 18,432 stored exchange comparisons. |
| XI–XII | sparse.csv, errors.csv | XI_XII_sparse: per-seed pooled F1, precision, recall and errors; FPR_empty uses only the 1,113 change-free pairs. SSIM/LPIPS use stored scores; PSNR uses each seed's mean MSE. errors.csv cross-checks ARS counts. |
| XIII | scene_counts.csv | subgroups, mask_contrasts, area_contrasts: paired scene bootstrap, 2,000 draws, seed 2026. Loss % in the table uses rel2_pct. |
| Image-detail diagnostic | LEVIR.csv, SYSU.csv | Console: unchanged-region detail association from stored variances and counts, including a LEVIR scene interval. |

**Limits.** This is statistical replay, not independent re-inference. The original attack generators, full training configurations, gradients, raw images and predictions are not included. The code does not regenerate the original confidence intervals in Tables IV, VI, IX or XI, original visual examples, or verify the training geography of external checkpoints. Overlapping WHU windows are not independent scenes. Stored perceptual metrics are not recomputed from RGB images. Do not interpret an empirical stress test as a certified robustness bound.

## Evaluation conventions

- C01–C05: LEVIR-CD (2,048 pairs); C06, C07 and C10: SYSU-CD (4,000); C08, C09 and C11: WHU-CD (2,369 filtered windows). C10 and C11 are the extra BIT and STANet-CDF0 configurations. See config.csv for model identifiers and checkpoint digests. No STANet-PAM results are mixed in.
- Pool TP, FP, FN, TN over the evaluation set first. F1 = 2 TP / (2 TP + FP + FN). T1 and T2 denote the original image being perturbed, not its slot. Gap in percentage points = 100 × (F1_T1 − F1_T2). Positive means T2 suffers the larger loss. W is the lower of the two F1 scores. Attack outputs use raw F1 units unless labeled pp.
- Main matrix: 11 × 7 × 3 = 231 paired conditions. Gaussian noise, local shift and haze have field seeds 2026, 2027 and 2028. The other four use 0 as a deterministic marker. Average pooled scores over field seeds **before** screening or choosing a detector. counts.csv has 11 clean and 858 single-date rows. SC1_pooled marks 60 reused pairs, not extra replications.
- A single-date miss is a strictly positive difference between the tested score and W. A false pass occurs when W < threshold ≤ tested score. Choose the best detector within each dataset/family/level by the tested score, then compare its W with the best available W; ties use the first code in ascending order. This is a retrospective diagnostic, not a model-selection validation split.
- Expected checks: T2-only testing misses 44/231 conditions, including 11 at least 1 pp, maximum 33.67 pp. At 0.70 it gives 2 false passes among 192 passes. WHU continuous mean gaps at 20/50/100 steps are −7.55, +3.54 and +7.80 pp.
- Order controls use three **training** seeds (42, 1234, 3047) and one random **field** seed (2026). order.npz contains counts indexed by order_index.csv row, original date, 128 parent scenes, then TP/FP/FN/TN. Clean counts are duplicated along the date axis. Resampling uses 10,000 shared scene draws with seed 2026. Reversed evaluation flips the slot gap, not the image gap. Attack seeds and training seeds are different experimental factors.

## Evaluate your own predictions

For aligned 0/1 maps, create **maps/detectorA/clean.npz** with arrays reference and CLEAN, plus e.g. **maps/detectorA/blur1.npz** with reference, T1 and T2. All arrays have the same shape (N,H,W), in the same sample order. T1 and T2 are predictions under separate single-date perturbations. Use a fresh destination:

```bash
python score_maps.py maps my_scores --dataset example
```

This produces my_scores/degradation_counts.csv for custom analysis, not a replacement for the reference data. Use evaluate.pixel_counts and evaluate.f1 for direct scoring.

## Optional model adapter

Install PyTorch and Pillow separately for your hardware. **python paired.py** runs a synthetic CPU smoke test (clean + 39 matched pairs); it does not use paper weights. To use your own binary detector:

```python
from pathlib import Path
from paired import evaluate_pairs
from evaluate import save

# Define predict and batches as described below, and put your model in eval mode.
rows = evaluate_pairs(predict, batches, "levircd", "my_detector", device="cuda")
save(Path("custom_counts.csv"), rows)
```

Each batch is (a, b, labels, names): two CPU float32 RGB tensors of shape N×3×H×W in [0,1], CPU binary labels N×H×W and unique sample names. predict(a,b) handles model-specific normalization and returns finite N×2×H×W logits, with channel 1 for change. The two evaluations are (degraded a, b) and (a, degraded b) with matched random fields. See degradations.py for all seven families and levels. Local shift and patchy haze are synthetic proxies.

For the original noise protocol, use CUDA, batch size 4, unchanged order and 256×256 tiles. CPU noise is not bitwise equivalent. Local fields also depend on exact dataset and image names. The recorded inference environment is in config.csv; different preprocessing, checkpoints, ordering or libraries may change predictions. The example adapter does not bundle the original loaders or reproduce their ordering automatically.
