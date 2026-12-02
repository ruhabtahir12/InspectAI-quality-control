# InspectAI: Intelligent Industrial Quality Control

Hexovate Solutions, AI Division. Intern project INSP-TASK-v1.0.
**Author:** [Your full name] | **Intern ID:** [ID] | **Submitted:** [date]

InspectAI looks at a photo of a manufactured item and decides **PASS**, **FAIL** or **REVIEW** (a human should look). It also returns a heatmap showing where the problem is, a 0-100 quality score and a severity band, and it logs every result to a database.

## How it works

| Product | Model | What it can say |
|---|---|---|
| bottle, screw, tile (MVTec AD) | **PatchCore** anomaly detector, trained on good items only | PASS, or REVIEW (borderline or unknown defect) |
| steel (NEU-DET) | **ResNet18** classifier, fine-tuned on 6 known defect types | FAIL (known defect, confidence 0.90 or higher), or REVIEW (low confidence) |

Each PatchCore product has **two lines** on its anomaly score, both set from held-aside good photos only:

- Score at or below the **low line** (95th percentile of good photos): **PASS**
- Between the low and **high line** (99th percentile): **REVIEW, borderline anomaly**
- Above the high line: **REVIEW, unknown defect**

| Product | Low line | High line |
|---|---|---|
| bottle | 0.3066 | 0.4299 |
| screw | 0.5127 | 0.7198 |
| tile | 0.4631 | 0.5419 |

The anomaly models never output FAIL, because they were never taught what any defect is called. Only the steel classifier names a defect.

## Results at a glance

All numbers were measured in the notebooks. More detail is in `MODEL_CARD.md` and `reports/TECHNICAL_REPORT.pdf`.

| Task | Baseline | Final | Metric |
|---|---|---|---|
| Bottle | 0.9817 | **1.0000** | image AUROC |
| Screw | 0.7297 | **0.9676** | image AUROC |
| Tile | 0.9859 | **1.0000** | image AUROC |
| Steel (6 classes) | 0.9965 (validation) | **0.9944** (locked test, 359 images) | macro-F1 |

Speed with models already loaded, on a Kaggle GPU: about 0.5 s per photo for bottle, screw and tile, and about 0.07 s for steel. The first call after start-up takes about 16 s while the model loads.

## Repository layout

```
app/
  engine.py            inspect(): image in, decision + heatmap + scores out; SQLite logging
  main.py              FastAPI service (/health, /inspect, /items)
notebooks/
  defect-detect.ipynb      training, calibration, thresholds, steel classifier
  inspectai-router.ipynb   router, scoring, database, reports, API code, demo
weights/
  router_config.json       lines and model file names (included)
  thresholds.json          high lines (included)
  *.ckpt, *.pt             trained weights (download link below)
scores/                    per-image anomaly scores
logs/                      run logs and result tables
outputs/reports/           30 sample item reports + 1 batch summary (HTML)
reports/TECHNICAL_REPORT.pdf
inspectai.db               example results database
MODEL_CARD.md   DATA_SOURCES.md   requirements.txt
```

## Trained weights

The four weight files are about 730 MB in total, so they are not in the repository.

**Download:** [PASTE LINK HERE]

Place them in `weights/`:

- `patchcore_cal_bottle_s42.ckpt`
- `patchcore_cal_screw_s42.ckpt`
- `patchcore_cal_tile_s42.ckpt`
- `neu_resnet18_best.pt`

## Quick start

1. Python 3.10 or newer, then `pip install -r requirements.txt`.
2. Download the weights into `weights/` (above).
3. Tell the code where the project folder is. The default is the Kaggle path, so set this first:

   ```bash
   export INSPECTAI_HOME=/path/to/this/repo     # folder that contains weights/
   ```

4. Run an inspection from the repo root:

   ```python
   from app import engine

   r = engine.inspect("photo.png", "bottle", batch_id="B001")   # bottle | screw | tile | steel
   r["id"] = engine.db_save(r)
   print(r["decision"], r["reason"], r["quality_score"], r["severity"])
   print(r["heatmap"])        # path to the saved heatmap image
   ```

   The first run downloads the `wide_resnet50_2` backbone, so it needs internet once.

5. Optional, start the API:

   ```bash
   uvicorn app.main:app --port 8000
   curl -X POST http://localhost:8000/inspect -F file=@photo.png -F product=bottle
   ```

   The JSON reply contains the decision, reason, confidence, quality score, severity, model version and a base64 heatmap. `GET /items` lists the saved results.

6. The Gradio demo (upload a photo, pick a product) is in the last cells of `notebooks/inspectai-router.ipynb`. The public link it prints lasts about a week, so see the demo video for a recording: [PASTE LINK HERE].

## Reproducing the training

Run the notebooks in this order. Seed 42 is used throughout.

1. `defect-detect.ipynb`: baselines, PatchCore training, calibration split, thresholds, steel classifier, duplicate check, locked-test evaluation.
2. `inspectai-router.ipynb`: loads the outputs of step 1 and builds the router, scoring, database, reports and demo.

Both notebooks expect the Kaggle dataset paths listed in `DATA_SOURCES.md`.

## Known limitations

- Only public benchmark photos were used. Nothing has been validated on real factory data.
- **Screw is the weakest product.** With the high line alone, about 40% of defective screws score below it. The low line catches most of them (3.4% still pass), but it was chosen after looking at the screw results, so that figure is exploratory.
- **Steel can never PASS.** All six NEU classes are defects, so the classifier has never seen a good steel sheet.
- The confidence value for PASS and REVIEW is a rough score built from the distance to the lines, not a calibrated probability.
- The quality score, severity bands and steel defect weights are simple placeholder rules. The severity labels used to compare Random Forest and XGBoost were derived from defect names, not given by experts.
- The FastAPI service was written but has not been load-tested. The Python function and the Gradio demo were run end to end.
- YOLO detection and ONNX/FP16 export were not done.
- Keep a human in the loop. REVIEW exists for exactly this reason.

## Licences

The training data are research datasets. MVTec AD is CC BY-NC-SA 4.0 (non-commercial). See `DATA_SOURCES.md` before any commercial use.
