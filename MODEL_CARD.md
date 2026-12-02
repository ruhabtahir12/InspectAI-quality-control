# Model Card: InspectAI

## 1. Model details

| | |
|---|---|
| Name | InspectAI router (v1, seed 42) |
| Owner | [Your full name], Hexovate Solutions AI Division intern project |
| Date | November 2026 |
| Type | Image inspection system made of two model families and a decision router |
| Frameworks | PyTorch, anomalib 2.7.0 (PatchCore), torchvision |

**Components**

| Component | Used for | Architecture | Weights file |
|---|---|---|---|
| Anomaly detector (per product) | bottle, screw, tile | PatchCore, `wide_resnet50_2` backbone, layers 2 and 3, coreset ratio 10% | `patchcore_cal_{product}_s42.ckpt` |
| Steel classifier | steel | ResNet18 fine-tuned for 12 epochs, 6 output classes | `neu_resnet18_best.pt` |
| Router | all | Rule-based thresholds, stored in `weights/router_config.json` | n/a |

**Outputs per image:** decision (PASS / FAIL / REVIEW), reason, confidence, anomaly score or steel class, heatmap (anomaly products), quality score 0-100, severity (none / minor / major / critical / unscored), model version, latency.

## 2. Intended use

- **Intended:** assist a human inspector by sorting photos of bottles, screws, tiles and hot-rolled steel into "looks fine", "known defect" and "needs a person to look".
- **Users:** quality engineers and the AI team, as a research prototype.
- **Out of scope:** replacing human inspection, safety-critical decisions, any product or imaging setup other than the four above, and commercial use without checking the dataset licences.

## 3. Training and evaluation data

See `DATA_SOURCES.md` for sources and licences.

| Data | Use | Size |
|---|---|---|
| MVTec AD bottle, screw, tile: good training photos | Fit PatchCore (80%) | 168 / 256 / 184 |
| Same, held aside | Calibrate the two lines (20%) | 41 / 64 / 46 |
| MVTec AD test folders | Evaluation only | good / defective: bottle 20 / 63, screw 41 / 119, tile 33 / 84 |
| NEU-DET train folder | Train 1,151, validation 288 | 6 classes, 200x200 grayscale |
| NEU-DET validation folder | **Locked test**, touched once at the end | 360 (359 after duplicate filter) |

Fit counts for screw and tile are computed from the 80/20 split of the standard MVTec training sets (320 and 230 images). Bottle (168) was printed by the notebook.

## 4. Results

All results are measured, with seed 42, single run. Higher is better unless noted.

### 4.1 Anomaly detection (image AUROC)

| Product | Baseline (ResNet50 nearest neighbour) | PatchCore, full training set | PatchCore, final (calibration split) |
|---|---|---|---|
| bottle | 0.9817 | 1.0000 | 1.0000 |
| screw | 0.7297 | 0.9666 | 0.9676 |
| tile | 0.9859 | 1.0000 | 1.0000 |

Pixel AUROC (full training set run): bottle 0.9856, screw 0.9889, tile 0.9557.

### 4.2 Decision lines on the test set

High line only (the 99th percentile of calibration normals):

| Product | False reject (good flagged) | Defect escape (defect passed) |
|---|---|---|
| bottle | 0.0% | 0.0% |
| screw | 0.0% | **40.3%** |
| tile | 0.0% | 1.2% |

Share of each screw defect type flagged by the high line: manipulated_front 42%, scratch_head 58%, scratch_neck 80%, thread_side 30%, thread_top 87%.

Two-line router (**post-hoc**: the low line was chosen after seeing screw results, so treat this as exploratory):

| Product | Good items passed | Good items sent to REVIEW | Defective items passed | Defective items sent to REVIEW |
|---|---|---|---|---|
| bottle | 100.0% | 0.0% | 0.0% | 100.0% |
| screw | 80.5% | 19.5% | 3.4% | 96.6% |
| tile | 93.9% | 6.1% | 0.0% | 100.0% |

### 4.3 Steel classifier (macro-F1)

| Model | Split | Macro-F1 |
|---|---|---|
| Frozen ResNet18 + logistic regression (baseline) | validation | 0.9965 |
| Fine-tuned ResNet18 | validation | 1.0000 |
| Frozen ResNet18 + logistic regression | cleaned validation (280 images) | 0.9787 |
| Fine-tuned ResNet18 | cleaned validation (280 images) | 1.0000 |
| **Fine-tuned ResNet18 (final)** | **locked test, 359 images** | **0.9944** (accuracy 0.9944, 357 of 359 correct) |

The 2 errors on the locked test: one inclusion predicted as pitted_surface, and one scratches predicted as inclusion.

### 4.4 Speed (models loaded, Kaggle GPU, includes pre- and post-processing)

| Product | Median | 95th percentile |
|---|---|---|
| bottle | 466 ms | 488 ms |
| screw | 523 ms | 538 ms |
| tile | 513 ms | 520 ms |
| steel | 69 ms | 201 ms |

The first call after start-up took about 16 s (model loading). The speed was measured on 11 photos per product.

### 4.5 Severity score comparison (5-fold cross-validation, macro-F1)

Rule baseline 0.543, Random Forest 0.683, XGBoost 0.698. **The labels are proxies**: they were assigned from the defect name (for example "crack = critical"), not by experts, so this only shows the models can reproduce that mapping.

## 5. Decision logic

- Anomaly products: score at or below the low line is PASS, between the lines is REVIEW (borderline), above the high line is REVIEW (unknown defect).
- Steel: FAIL if the top class has confidence of 0.90 or more, otherwise REVIEW (unknown defect, unscored).
- Every result is stored with the model file name and the lines used, so any decision can be traced.

## 6. Limitations and risks

- **Benchmark data only.** MVTec AD and NEU-DET are clean, studio-style images. Real factory lighting, camera and product changes were not tested, and performance there is unknown.
- **NEU images are very similar to each other.** For 159 of 288 validation images, the most similar training image had similarity above 0.95. The cleaned evaluation lowers but does not remove this, so the steel scores are likely optimistic.
- **Screw defects can slip through.** See 4.2. thread_side defects are the hardest.
- **Steel has no "good" class**, so it cannot PASS. A sheet with no defect, or a defect type outside the six, may still be forced into one of them if the classifier is confident.
- **Heuristic confidence and scores.** Confidence for PASS and REVIEW is not a probability. The quality score formula and the steel defect weights (0.5 to 0.8) are my own placeholders, not factory knowledge.
- **Small test sets.** Each product has 20 to 120 test images, so one image changes a rate noticeably. Results come from a single seed.
- **Calibration set size.** The lines come from 41 to 64 good photos each, so the 99th percentile is estimated from very few points.

## 7. Ethical and safety notes

- Keep a human in the loop. A wrong PASS could let a defective item ship. Every uncertain case goes to REVIEW by design.
- No personal data is used.
- The training data are non-commercial research datasets (see `DATA_SOURCES.md`).

## 8. How to cite or reproduce

See `README.md`. Seed 42. Notebooks are in `notebooks/`. The trained weights are linked from the README.
