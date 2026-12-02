# DATA_SOURCES

Every dataset and pretrained model used in InspectAI. No data was created or labelled by hand. No raw images are included in this repository.

## Datasets

### 1. MVTec AD (bottle, screw, tile only)

| Field | Value |
|---|---|
| Used for | Anomaly detection on bottle, screw and tile photos |
| Official page | https://www.mvtec.com/company/research/datasets/mvtec-ad |
| Copy used | Kaggle mirror `ipythonx/mvtec-ad` |
| Licence | **CC BY-NC-SA 4.0** (Attribution-NonCommercial-ShareAlike). The dataset authors state it must not be used for commercial purposes; commercial use requires contacting MVTec. |
| Citation | Bergmann, Fauser, Sattlegger, Steger. "A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection." IEEE CVPR, 2019. |
| Contents used | Defect-free `train/good` images, plus the `test` folders (good and defective) and `ground_truth` masks |

How it was used:

- `train/good` images were split 80/20 with seed 42. 80% were used to fit PatchCore. 20% were **held out as calibration normals** (bottle 41, screw 64, tile 46) and were used only to set the decision lines.
- The `test` folders were used only for evaluation, never for fitting or choosing thresholds, except for one decision noted in the technical report: the low review line was chosen after seeing screw results, so its numbers are exploratory.
- The other 12 MVTec categories were not used.

### 2. NEU-DET (NEU Surface Defect Database)

| Field | Value |
|---|---|
| Used for | Classifying 6 hot-rolled steel defect types |
| Original source | Northeastern University. IEEE DataPort listing: https://ieee-dataport.org/documents/neu-det (DOI 10.21227/j84r-f770) |
| Copy used | Kaggle mirror `kaustubhdikshit/neu-surface-defect-database` |
| Licence | **Not stated** on the IEEE DataPort page I checked. I did not check the Kaggle page. **Before submitting, open the Kaggle dataset page and copy its licence here:** `[LICENCE: ________]` |
| Citation | Song, K. and Yan, Y. "A noise robust method based on completed local binary patterns for hot-rolled steel strip surface defects." Applied Surface Science, 2013. |
| Contents | 1,800 grayscale images (200x200), 6 classes x 300: crazing, inclusion, patches, pitted_surface, rolled-in_scale, scratches |

How it was used:

- One image (`crazing_240`) was excluded.
- The `train` folder (1,439 images) was split 80/20, stratified by class, seed 42: **1,151 train / 288 validation**.
- The `validation` folder (360 images) was kept **locked** as the test set and touched only for the final evaluation.
- A near-duplicate check removed 8 validation images and 1 test image (similarity 0.98 or higher) from the cleaned evaluation lists. See the technical report.

## Files derived from the datasets

| File | What it is |
|---|---|
| `data/neu_train.csv`, `neu_val.csv`, `neu_val_clean.csv`, `neu_test_LOCKED.csv`, `neu_test_LOCKED_clean.csv` | Lists of image paths and labels (no images) |
| `scores/{bottle,screw,tile}_scores.csv` | PatchCore anomaly score for each calibration and test image |
| `logs/*.csv` | Run logs and result tables |

## Pretrained models

| Model | Used for | Source | Licence |
|---|---|---|---|
| ResNet50 (ImageNet, torchvision `IMAGENET1K_V2`) | Anomaly baseline features | torchvision | Check the torchvision model page |
| `wide_resnet50_2` | PatchCore backbone, downloaded by anomalib at first run | timm / Hugging Face Hub | Check the model page |
| ResNet18 (ImageNet, torchvision `IMAGENET1K_V1`) | Starting point for the steel classifier | torchvision | Check the torchvision model page |

Our own trained weights (`patchcore_cal_*_s42.ckpt`, `neu_resnet18_best.pt`) are derived from the data above. Because MVTec AD is non-commercial, treat them as research and internal-evaluation weights.
