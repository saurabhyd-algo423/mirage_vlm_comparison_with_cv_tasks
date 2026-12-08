# Mirage experiments — can a 22 MB VLM replace our CV models?

This folder benchmarks **[Mirage](https://huggingface.co/Cactus-Compute/mirage)**, Cactus Compute's ~22 MB on-device
vision-language model, against the computer-vision models already used in the Aksha use cases:

| # | Use case | Existing model | Test data |
|---|---|---|---|
| 1 | Object detection (bank site) | YOLOv10m (`object_detection/best.onnx`) | 369 images, 756 boxes |
| 2 | PPE detection | YOLOv10m (`ppe_experiment/ppe/best.onnx`) | 60 images, 283 boxes |
| 3 | Mobile phone detection | YOLO11s (`mobile_poc/.../phone_detect_v2/weights/best.pt`) | 100 images, 113 boxes |
| 4 | Fire & smoke | YOLOv11-cls and SigLIP2 classifiers (pretrained, Hugging Face) | 150 images |
| 5 | ANPR (number-plate reading) | fast-plate-ocr and EasyOCR (open source) | 65 annotated plates |
| 6 | ANPR, deployed pipeline | YOLO11m plate detector + PaddleOCR (`india_paddle_lib_cpu/`) | same 65 plates, read from the detector's crops |

Every model runs on the **same images**, on the **same machine (Windows, CPU only, 8 threads, no GPU)**, and is
scored by the **same evaluation code**, so the numbers can be compared directly.

**Full results:** [`mirage_results/COMPARISON.md`](mirage_results/COMPARISON.md)

> **About this repository:** it contains the benchmark code and summary results only. The test images, trained model
> weights, notebooks, per-image predictions and `benchmark/anpr_annotations.py` (real plate numbers) are kept private,
> so the scripts need that data in the folder layout described in [section 3](#3-folder-layout) before they can run.
> `benchmark/make_report.py` runs from the included `metrics.json` files alone.

---

## Table of contents

1. [Results at a glance](#1-results-at-a-glance)
2. [What is Mirage?](#2-what-is-mirage)
3. [Folder layout](#3-folder-layout)
4. [Setup](#4-setup)
5. [Running the benchmarks](#5-running-the-benchmarks)
6. [How each use case is evaluated](#6-how-each-use-case-is-evaluated)
7. [Metrics explained](#7-metrics-explained)
8. [Output files](#8-output-files)
9. [Data issues found along the way](#9-data-issues-found-along-the-way)
10. [Caveats and limitations](#10-caveats-and-limitations)
11. [Recommendations and next steps](#11-recommendations-and-next-steps)

---

## 1. Results at a glance

| Use case | Metric | Existing model | Mirage | Existing latency | Mirage latency | Better |
|---|---|---|---|---|---|---|
| Object detection | mAP50 | **0.874** | 0.068 | 810 ms | 1.3 s | Existing (YOLO) |
| PPE detection | mAP50 (classes Mirage can name) | **0.781** | 0.200 | 615 ms | 1.4 s | Existing (YOLO) |
| Mobile phone detection | mAP50 | **0.560** | 0.058 | 585 ms | 3.6 s | Existing (YOLO) |
| Mobile phones with SAHI tiling (640 px tiles) | mAP50 | **0.518** | 0.062 | 3.2 s | 14.9 s | Existing (YOLO, without SAHI) |
| Gate open / closed | accuracy | **0.997** | 0.477 | – | 1.1 s | Existing (YOLO) |
| Fire & smoke | mean F1 (fire + smoke) | 0.422 | **0.620** | 51 ms | 1.2 s | Mirage for smoke, YOLOv11-cls for fire |
| ANPR | exact plates (of 65) | **23** | 10 | 39 ms | 11.5 s | Existing (fast-plate-ocr) |
| ANPR, deployed pipeline (same detector crops) | exact plates (of 65) | **56** | 11 | 1.4 s | 2.2 s | Existing (PaddleOCR) |

**Bottom line**

- Mirage is **far behind on every task that needs boxes** (object, PPE and phone detection) and on plate reading.
  Given exactly the plate crops the deployed detector hands PaddleOCR, it reads 11 of 65 plates; PaddleOCR reads 56.
- Its one strength is **recognising smoke**: 25 of 27 smoke images correct, where both fire classifiers score 0 on smoke.
- It is **slower than the existing models in every case** on this PC, even though its weights are much smaller,
  because it writes its answer out token by token instead of predicting all boxes in one pass.
- Its realistic role is a **second-stage checker** (yes/no questions on crops, smoke confirmation), not a replacement
  detector. See [section 11](#11-recommendations-and-next-steps).

---

## 2. What is Mirage?

- **Who / what:** a small vision-language model from Cactus Compute, built for phones and other on-device hardware.
- **Size:** about 22 MB compressed (`mirage.cact`).
- **Licence:** Apache 2.0, including the Cactus runtime binaries.
- **Package:** `pip install cactus-compute` (version **4.2.7** used here). Weights and the inference engine download
  from Hugging Face on first use and are cached in `~/.cache/huggingface`.
- **Platforms:** Windows, macOS and Linux (x64 and ARM64), Android and iOS. It is optimised for phone and Apple chips,
  so the Windows x86 CPU timings here are likely its worst case.

### The two calls used in this project

**`describe()`: open-ended scene and object description**

```python
import cactus
m = cactus.Mirage()
r = m.describe("image.jpg", sections=["objects"], fields=["bbox", "score"], keywords=["person", "helmet"])
# {"objects": [{"id": 1, "name": "helmet", "bbox": [427, 34, 562, 139], "score": 0.64}, ...]}
```

- **Box coordinates are not pixels.** `bbox` is `[x1, y1, x2, y2]` scaled to **0–1000** on each axis, so convert with
  `x_px = x * width / 1000`.
- **Names are free text** ("man", "hard hat", "metal sheet"), not a fixed class list, so they have to be mapped to our
  classes (`MIRAGE_SYNONYMS` in `benchmark/common.py`).
- **`keywords`** is an optional vocabulary hint. It helps on some tasks and hurts on others (see the ablation in
  `COMPARISON.md`).
- **Other sections and fields:** `text` (OCR), `mask` (polygons), `scene`, `position` and `description`. Asking only
  for what you need makes calls much faster (4.3 s → ~1.3 s in testing).

**`extract()`: constrained answers with probabilities**

```python
m.extract("image.jpg", {"scene": {"enum": ["fire", "smoke", "normal"]}})
# {"form": {"scene": {"value": "smoke", "probabilities": {"fire": 0.21, "smoke": 0.55, "normal": 0.12, "-": 0.12}}}}
```

`"-"` appears to mean "none / can't tell", and it is excluded before picking the top answer. This was the fastest
call (~1.1 s on CPU).

---

## 3. Folder layout

```
mirage_experiments/
├── README.md                     ← this file
├── .venv/                        Python 3.11 virtual environment (not for sharing)
├── .venv_paddle/                 separate environment for PaddleOCR (deployed ANPR pipeline only)
│
├── benchmark/                    all benchmark code
│   ├── common.py                 datasets, Mirage name→class mapping, shared detection metrics
│   ├── run_detection.py          YOLO / Mirage on object_detection, ppe, mobile
│   ├── run_gate_state.py         gate open/closed as an image-level question
│   ├── run_firesmoke.py          YOLOv11-cls, SigLIP2, Mirage on fire & smoke
│   ├── run_anpr_ocr.py           fast-plate-ocr + EasyOCR on the ANPR plate crops
│   ├── make_anpr_comparison.py   builds the ANPR comparison CSVs
│   ├── run_anpr_pipeline.py      Mirage + fast-plate-ocr on the deployed detector's exact plate crops
│   ├── run_paddle_pipeline.py    re-runs the deployed pipeline (anpr.py, unchanged) in .venv_paddle
│   ├── split_manifest.py         split manifests, near-duplicate / leakage check, video-level phone split
│   ├── run_sahi.py               SAHI tiled inference for phones: YOLO and Mirage, recall by phone size
│   ├── make_report.py            builds mirage_results/COMPARISON.md and the CSVs
│   ├── anpr_annotations.py       plate boxes copied from the ANPR notebook (private, not in the repo)
│   ├── requirements.txt          pinned package versions
│   └── README.md                 short command reference
│
├── mirage_results/               all outputs
│   ├── COMPARISON.md             the full report
│   ├── detection_comparison.csv  per-class detection scores (object, PPE, phone)
│   ├── fire_smoke_comparison.csv
│   ├── fire_smoke_box_detection.csv
│   ├── anpr/                     ANPR comparison CSVs; pipeline/ holds the deployed-pipeline runs
│   └── <task>/<model>/           metrics.json, predictions.json, Mirage raw_outputs.json
│                                 (abl_* ablation folders keep metrics.json only)
│
├── splits/                       split manifests
│   ├── phone/                    current + proposed manifests, leakage_report.md, train/val/test.txt, data yaml
│   ├── test_sets_summary.json    duplicates and distinct scenes per test set
│   └── <task>/test_manifest.csv  per-image test manifests for the other tasks (private)
│
├── object_detection/             best.onnx, data.yaml, test/images + test/labels
├── ppe_experiment/ppe/           best.onnx, ppe.names, Test/images + Test/labels
├── mobile_poc/                   train.py, runs/detect/phone_detect_v2/weights/best.pt
├── fire&smoke/                   input/images, input/annotations/instances.json, original notebook
├── india_paddle_lib_cpu/         deployed ANPR: anpr.onnx (YOLO11m plate detector), app/anpr.py + main.py, output/
└── ANPR Benchmarking/            100 annotated images, Mirage Colab run outputs, crops/, baselines/,
                                  det_crops_pipeline/ (the exact detector crops)
```

The phone test images live **outside** this folder, in `..\mob_detection_data\og_data\test` (see
[section 9](#9-data-issues-found-along-the-way)).

---

## 4. Setup

Run these from the `mirage_experiments` folder (Windows PowerShell):

```powershell
py -3.11 -m venv .venv
```

```powershell
.venv\Scripts\python -m pip install -r benchmark\requirements.txt
```

```powershell
$env:CACTUS_TELEMETRY = "0"
```

- **`CACTUS_TELEMETRY=0`** turns off Cactus's anonymous usage counts. The scripts also set it themselves.
- **No GPU is needed.** Everything runs on CPU, so timings will differ on other machines.
- **First runs download models from the internet:** Mirage (~22 MB), the SigLIP2 classifier (~370 MB), YOLOv11-cls,
  fast-plate-ocr and EasyOCR. If a download fails with an SSL certificate error, simply re-run the script.
- **PaddleOCR gets its own environment** so it can't clash with the main one. Use PaddlePaddle **3.2.2**: 3.3.x
  crashes on Windows CPU with `ConvertPirAttribute2RuntimeAttribute not support` (a oneDNN bug).

  ```powershell
  py -3.11 -m venv .venv_paddle
  ```

  ```powershell
  .venv_paddle\Scripts\python -m pip install paddleocr==3.8.0 paddlepaddle==3.2.2 onnxruntime opencv-python
  ```
- **Windows symlink warning:** Hugging Face may warn that it can't use symlinks on Windows. This is harmless; it only
  uses a little more disk space.

---

## 5. Running the benchmarks

Each script writes into `mirage_results/`. Finish with `make_report.py` to rebuild `COMPARISON.md` and the CSVs.

### Object detection, PPE and mobile phone detection

```powershell
.venv\Scripts\python benchmark\run_detection.py --task object_detection --model yolo
```

```powershell
.venv\Scripts\python benchmark\run_detection.py --task object_detection --model mirage --no-keywords --conf -1
```

```powershell
.venv\Scripts\python benchmark\run_detection.py --task ppe --model yolo
```

```powershell
.venv\Scripts\python benchmark\run_detection.py --task ppe --model mirage --conf -1
```

```powershell
.venv\Scripts\python benchmark\run_detection.py --task mobile --model yolo
```

```powershell
.venv\Scripts\python benchmark\run_detection.py --task mobile --model mirage --conf -1
```

`run_detection.py` options:

| Option | Meaning |
|---|---|
| `--task` | `object_detection`, `ppe` or `mobile` |
| `--model` | `yolo` (your trained weights) or `mirage` |
| `--no-keywords` | Mirage: don't pass the class names as a vocabulary hint |
| `--conf` | Mirage score threshold; `-1` = engine default (best in every ablation) |
| `--limit N` | evaluate only the first N images (quick tests and ablations) |
| `--tag NAME` | output sub-folder name, e.g. `abl_kw_default` for ablation runs |

The Mirage commands above use the best configuration found for each task.

### Gate open / closed

Needs the object-detection YOLO run first, because it reuses YOLO's predictions.

```powershell
.venv\Scripts\python benchmark\run_gate_state.py
```

### Fire & smoke

```powershell
.venv\Scripts\python benchmark\run_firesmoke.py --model yolov11_cls
```

```powershell
.venv\Scripts\python benchmark\run_firesmoke.py --model siglip2_classifier
```

```powershell
.venv\Scripts\python benchmark\run_firesmoke.py --model mirage
```

### ANPR

Mirage's ANPR results come from the Colab notebook run in `ANPR Benchmarking/` (`crop_ocr.csv`,
`raw_outputs.jsonl`, `summary.json`). The open-source baselines run locally:

```powershell
.venv\Scripts\python benchmark\run_anpr_ocr.py
```

```powershell
.venv\Scripts\python benchmark\make_anpr_comparison.py
```

> ⚠️ **`make_anpr_comparison.py` overwrites `mirage_results/anpr/anpr_summary_comparison.csv`.** That file currently
> holds a hand-edited version (6 rows, where `mirage_plate_fixed` carries the rejoined Mirage result). Back it up
> before re-running this script.

To add another plate reader, save its output as `ANPR Benchmarking/baselines/<model_name>.csv` with columns
`image_name, box_number, predicted_text` (plus `ms` for timing), then re-run `make_anpr_comparison.py`.

### ANPR — deployed pipeline vs. Mirage

Run the Mirage side first (it writes the exact detector crops), then the deployed pipeline in its own environment:

```powershell
.venv\Scripts\python benchmark\run_anpr_pipeline.py --crop-mode pipeline --models paddle mirage fast_plate_ocr easyocr
```

```powershell
.venv_paddle\Scripts\python benchmark\run_paddle_pipeline.py
```

`--crop-mode shrunk_upscaled` repeats the Mirage run on the older notebook-style crops instead (small margin removed,
upscaled to 480 px); it scored about the same (10 vs 11 exact).

### Mobile phones with SAHI (tiled inference)

```powershell
.venv\Scripts\python benchmark\run_sahi.py --model yolo --tag yolo_sahi_noslice --slice 0
.venv\Scripts\python benchmark\run_sahi.py --model yolo --tag yolo_sahi_640
.venv\Scripts\python benchmark\run_sahi.py --model yolo --tag yolo_sahi_640_slices_only --no-full
.venv\Scripts\python benchmark\run_sahi.py --model yolo --tag yolo_sahi_480 --slice 480
.venv\Scripts\python benchmark\run_sahi.py --model mirage --tag mirage_sahi_640
.venv\Scripts\python benchmark\run_sahi.py --size-report
```

- Each frame is cut into overlapping tiles (default 640 px, overlap 0.2). The detector runs on every tile and, unless
  `--no-full`, once on the whole frame; boxes are merged with SAHI's GREEDYNMM (IOS ≥ 0.5).
- Mirage gets the same tiles, with the same keywords and default threshold as its plain run.
- `--size-report` adds recall by phone size (tiny < 24 px, small 24–64 px, larger > 64 px at the 960 px model input)
  to every phone run's `metrics.json`, including the plain YOLO and Mirage runs.
- Uses `sahi==0.14.2` (in `benchmark\requirements.txt`).

**Result:** SAHI does not help the phone YOLO model on this test set: mAP50 drops from 0.560 to 0.518 and it is
about 5–10× slower. Only 29 of 113 phones are under 64 px at the model input, and SAHI doesn't find more of them.
Tiles without the whole-frame pass are much worse (mAP50 0.208), because big phones get cut in half. For Mirage,
SAHI finds small phones it missed before (9 of 27, from 0), but adds about three times as many false boxes; mAP50
stays at 0.06 and it takes ~15 s per image.

### Split manifests and leakage check

```powershell
.venv\Scripts\python benchmark\split_manifest.py phone
```

```powershell
.venv\Scripts\python benchmark\split_manifest.py tests
```

**`phone`:**
- **Manifests:** writes one row per image (split, source video, frame, SHA-256, perceptual hash, box count and size)
  for the current split and for a proposed video-level split.
- **Leakage report:** counts exact duplicates, near-duplicates (dHash distance ≤ 6) and same-video neighbouring
  frames across splits.
- **Proposed split:** whole videos are assigned to train / val / test, and similar shots are kept together. `hp_` /
  `mp_` / `lp_` are collections of unrelated stills, so they are spread ~70/15/15 still by still.
- **Training files:** writes `train.txt` / `val.txt` / `test.txt` and `data_video_split.yaml` for YOLO training,
  without copying any images. The `.txt` files hold absolute paths, so re-run the script on another machine.

**`tests`:** writes a test manifest for every other task, plus a count of duplicates and distinct scenes.

### Build the report

```powershell
.venv\Scripts\python benchmark\make_report.py
```

This only reads results, so it's always safe to re-run.

### Approximate run times on this PC

| Step | Time |
|---|---|
| YOLO, any task | 1–5 min |
| Mirage, object detection (369 images) | ~10 min |
| Mirage, PPE or phones (60–100 images) | 2–6 min |
| Fire & smoke, all three models | ~5 min |
| ANPR baselines | ~2 min |
| ANPR deployed pipeline + Mirage on its crops | ~5 min each |
| Split manifests (phone + test sets) | ~3 min |
| YOLO + SAHI on phones (per config) | 5–10 min |
| Mirage + SAHI on phones | ~25 min |

---

## 6. How each use case is evaluated

### Object detection, PPE, mobile phones (box detection)

- **YOLO** runs at a very low threshold (`conf=0.001`) so the full precision-recall curve can be measured. It uses
  640 px input, or 960 px for the phone model, matching how each was trained.
- **Mirage** runs `describe(sections=["objects"], fields=["bbox","score"])`. Its 0–1000 boxes are converted to pixels,
  and its free-text names are mapped to dataset classes with the synonym lists in `benchmark/common.py`. Names that
  match no class are dropped and listed in the report (e.g. "text", "wall", "man").
- **Negative / attribute classes** like `No-Shoes`, `No-Goggles` and `no helmet` can't be produced by Mirage. They're
  reported as **N/A**, and Mirage is compared to YOLO on the classes it *can* name.
- **Mirage's gates:** Mirage only says "gate", so each gate crop gets a second open-vs-closed question.
- **Ablation:** four Mirage configurations (keywords on/off × threshold 0.05 / default) were compared on each task,
  and the best one was used. The full table is in `COMPARISON.md`.

### Gate open / closed (image level)

Mirage can't draw boxes around the gates (it calls them "metal sheet" or "carpet"), so this asks the question a VLM is
built for: *"is the gate open or closed?"* on the whole frame. It runs on the 300 test frames that show one gate state,
using `extract(form={gate: enum[open, closed]})`, and compares against the class of YOLO's top gate box.

### Fire & smoke (image classification)

- **Ground truth** follows the same rule as the original notebook: an image with a fire box is "fire", otherwise an
  image with a smoke box is "smoke". That gives 123 fire and 27 smoke images. There are **no normal images**.
- **YOLOv11-cls** (`OceanCV/Fire_Detection`) and **SigLIP2** (`prithivMLmods/Fire-Detection-Siglip2`) are used as
  pretrained, with no training.
- **Mirage** uses `extract(form={scene: enum[fire, smoke, normal]})`.
- **Mirage boxes:** Mirage is also scored as a fire/smoke box detector against the COCO boxes; the classifiers can't
  do this.

### ANPR (plate reading)

- **Same crops for every model:** all models read the same 65 annotated plate crops, rebuilt exactly as in the
  notebook (annotation overlays erased, small margin, upscaled to 480 px).
- **Baselines:** **fast-plate-ocr** (`cct-s-v2-global-model`, MIT licence, built for plates) and **EasyOCR**
  (Apache 2.0, general OCR).
- **`_plate_fixed` variants** apply an Indian plate-format correction to every model's output, explained in
  [section 7](#7-metrics-explained).
- **For Mirage**, the corrected result also **joins all of its text pieces in reading order**. The notebook kept only
  pieces containing digits, which threw away correct reads such as `KL` `07` `AB` `1234` (made-up example).

### ANPR — deployed pipeline

- **The pipeline runs unchanged:** `india_paddle_lib_cpu/app/anpr.py` finds plates with the YOLO11m detector
  (`anpr.onnx`, 640 px, conf 0.25, NMS 0.45) and passes PaddleOCR the raw box `frame[y1:y2, x1:x2]`, with no padding,
  no resizing, and `strip()` as the only clean-up.
- **Mirage, fast-plate-ocr and EasyOCR get exactly that crop**, never the full frame. The script checks that every crop is the detector box's
  exact size.
- **Every miss is split in two:** *detector missed* means no detector box overlaps the plate by IoU ≥ 0.5; *OCR
  misread* means the box was found but the text is wrong.
- **Two PaddleOCR numbers are reported:**
  - **end to end:** detector + OCR on the whole frame;
  - **OCR only:** PaddleOCR on the same crops Mirage read, which compares the two readers directly.
- **Overlays:** only annotated copies of the frames exist (the pipeline drew a green box and its text on each plate).
  Those drawings are painted out before anything runs.

---

## 7. Metrics explained

### Detection

| Metric | Meaning |
|---|---|
| **AP50 / mAP50** | Average precision when a predicted box counts as correct if it overlaps the true box by ≥ 50% (IoU ≥ 0.5). mAP = mean over classes. 1.0 = perfect. |
| **AP50-95 / mAP50-95** | Same, averaged over overlap thresholds 0.50–0.95. Rewards tight, accurate boxes. |
| **Precision (P)** | Of the boxes the model drew, the fraction that were right. |
| **Recall (R)** | Of the real objects, the fraction the model found. |
| **F1** | Balance of P and R. |
| **Found / missed / wrong** | Box counts: correct boxes, real objects not found, and boxes with no matching object. |

- **mAP** is computed with **pycocotools** (the standard COCO evaluator, 101-point interpolation).
- **P, R, F1 and the counts** are taken at each class's **best-F1 confidence threshold**, the same convention
  Ultralytics uses.
- **Small classes are noisy.** Classes with 1–2 boxes (motorbike, Goggles) swing from 0 to 1 on a single detection.

### Fire & smoke

| Metric | Meaning |
|---|---|
| **Caught (exact)** | The model named the right class. |
| **Caught (as hazard)** | The model said fire *or* smoke, even if the wrong one, so an alarm would still go off. |
| **Missed** | The model said "normal". |
| **Hazard recall** | Share of all images caught as a hazard. |

### ANPR

| Metric | Meaning |
|---|---|
| **Exact** | Whole plate read with every character correct. |
| **Within 1 char** | At most one character wrong, missing or extra. |
| **CER** | Character error rate: total character edits needed ÷ total characters. Lower is better. |
| **Empty outputs** | Plates where the model returned no text. |
| **Valid plate format** | Output matches the Indian plate pattern. |

**Plate-format correction (`_plate_fixed`).** Indian plates follow `STATE (2 letters) + RTO (1–2 digits) + SERIES
(0–3 letters) + NUMBER (1–4 digits)`, e.g. `KL 07 AB 1234` (made-up). The correction finds the split of the OCR text that fits
this pattern with the fewest look-alike swaps (O↔0, I↔1, B↔8, S↔5, Z↔2, G↔6), using only valid state codes.

- It **never uses the correct answer**, so it works the same on live footage.
- It **only keeps results of 8+ characters**; anything shorter keeps the original text.
- It **can't recover characters the model never read**, or fix a wrong letter that is still a letter (N vs W).

---

## 8. Output files

| File | Contents |
|---|---|
| `mirage_results/COMPARISON.md` | Full report: summary, every table, ablation, notes |
| `mirage_results/detection_comparison.csv` | One row per task × model × class: `n_gt`, `n_detected`, `n_missed`, `n_false_positives`, `conf_threshold`, mAP50, mAP50-95, P, R, F1 |
| `mirage_results/fire_smoke_comparison.csv` | One row per model: fire/smoke images caught (exact / as hazard / missed), accuracy, mean P/R/F1, latency |
| `mirage_results/fire_smoke_box_detection.csv` | Mirage as a fire/smoke box detector |
| `mirage_results/anpr/anpr_comparison.csv` | One row per plate: true text, every model's reading, exact match, edit distance, best model |
| `mirage_results/anpr/anpr_summary_comparison.csv` | One row per model (hand-edited, see the warning in section 5) |
| `mirage_results/<task>/<model>/metrics.json` | All metrics and timings for one run |
| `mirage_results/<task>/<model>/predictions.json` | Every predicted box (COCO format, pixel coordinates) |
| `mirage_results/<task>/mirage/raw_outputs.json` | Mirage's untouched output for every image |
| `ANPR Benchmarking/crops/` | The 65 plate crops all ANPR models read |
| `ANPR Benchmarking/baselines/*.csv` | fast-plate-ocr and EasyOCR readings |
| `mirage_results/anpr/anpr_pipeline_summary.csv` | Deployed pipeline vs. Mirage: exact, within 1 char, detector missed, OCR misread, CER, latency (counts only, no plate numbers) |
| `mirage_results/anpr/pipeline/pipeline/` | Mirage, fast-plate-ocr and EasyOCR on the exact detector crops: `per_plate.csv` (private), `summary.json` |
| `mirage_results/mobile/{yolo,mirage}_sahi_*/` | SAHI runs: `metrics.json` (with SAHI settings and `recall_by_size`), `predictions.json` |
| `mirage_results/anpr/pipeline/paddle_local/` | Deployed pipeline re-run on this PC: `per_plate.csv` (private), `summary.json`, `full_pipeline_predictions.json` |
| `ANPR Benchmarking/det_crops_pipeline/` | The exact detector crops PaddleOCR and Mirage both read |
| `splits/phone/manifest_current.csv` | Phone dataset as currently split: file, split, source video, frame, size, boxes, hard-negative flag, SHA-256, dHash |
| `splits/phone/manifest_proposed.csv` | Same, with the proposed video-level split and the group each image belongs to |
| `splits/phone/leakage_report.md` | Leakage numbers and per-source tables for both splits, plus caveats |
| `splits/phone/{train,val,test}.txt`, `data_video_split.yaml` | Proposed split, ready for `yolo detect train data=...` (local paths) |
| `splits/test_sets_summary.json` | Per test set: images, exact duplicates, near-duplicate pairs, distinct scenes |
| `splits/<task>/test_manifest.csv` | Per-image test manifest for object detection, PPE, fire & smoke, ANPR (private) |

---

## 9. Data issues found along the way

These affect how earlier results should be read.

1. **The fire & smoke notebook overstated YOLOv11-cls.**
   - **Bug:** `firesmoke_classifier_comparison.ipynb` maps labels with a substring check (`'fire' in label`), so the
     model's `'No fire'` class counted as fire.
   - **Effect:** every image was scored as a fire prediction, giving accuracy 0.820. With the bug fixed, it's
     **0.727**. SigLIP2 reproduced the notebook exactly (0.580).
2. **Both `best.onnx` files are YOLOv10m, not YOLO11,** according to their ONNX metadata.
3. **The object-detection test set may overlap training data.** YOLO scores perfectly on gates (AP 1.000) and almost
   perfectly on people. Check that `object_detection/test` was not drawn from the same video frames as training.
4. **The original `mobile_poc/test` was incomplete and mismatched.** It had 27 images and 25 labels, but only 4 file
   names paired up, so it was removed. The full 100-image test split in `..\mob_detection_data\og_data\test` is used
   instead. `phone_detect_v2` was trained on that dataset. No test file is copied byte for byte into train or val,
   but the split was random per frame, so the test set leaks heavily (issue 10).
5. **The ANPR notebook discarded part of Mirage's output.** When Mirage split a plate into pieces, the notebook kept
   only pieces with digits, e.g. `KL` `07` `AB` `1234` → `071234` (made-up example). Joining all pieces in reading order raised Mirage
   from 8 to 10 exact plates.
6. **The fire & smoke test set has no normal images.** So it measures missed hazards, not false alarms.
7. **The ANPR plate boxes come from the deployed detector itself.** They match its boxes almost pixel for pixel, so
   "the detector found 65/65" is optimistic. A fair detector score needs plates labelled independently, including
   any the detector misses.
8. **Only annotated copies of the ANPR frames exist.** Painting out the drawn boxes drops 3 plates below the detector's
   0.25 threshold in the re-run (the original deployed run found them at 0.54–0.65). `20230515_125709 - Copy.jpg` is a
   byte-identical duplicate that the original run skipped; its original's result is used.
9. **The deployed code uses `lang="japan"` for PaddleOCR.** In PaddleOCR 3.8 it loads the same PP-OCRv6 models as
   `lang="en"`, with identical results. The deployed device may run a different version.
10. **The phone test set leaks into training** (`splits/phone/leakage_report.md`).
    - **Why:** `og_data` was split randomly per frame, so frames from the same video land in train, val and test.
    - **Size:**
      - 49 of the 100 test images have a near-duplicate in train or val;
      - 35 have a frame of the same video one frame away (57 within 25 frames);
      - 1,007 near-duplicate pairs cross the splits.
    - **Effect:** the phone scores (recall 0.54 etc.) are optimistic for new footage.
    - **Fix:** a video-level split with zero cross-split near-duplicates is proposed in `splits/phone/`.
    - **Correction:** an earlier count of "74 adjacent frames" wrongly treated `hp_`/`mp_`/`lp_` ids as video frames.
11. **The phone dataset has no hard negatives.** Every one of the 1,256 images contains a phone, so false alarms on
    phone-free frames can't be measured.
12. **Test sets have far fewer independent scenes than images** (`splits/test_sets_summary.json`):
    - **Bank site:** 369 frames fall into **12** near-duplicate clusters, roughly one per fixed camera view.
    - **PPE:** 60 images fall into **16** clusters, and **7** are byte-identical duplicates of other test images.
    - **Fire & smoke** (144 of 150) and **ANPR** (99 of 100) are mostly distinct.

    Treat bank-site and PPE scores as coming from about a dozen views, not hundreds of samples.

---

## 10. Caveats and limitations

- **CPU only:** all timings are from one Windows PC without a GPU. Mirage is optimised for phone and Apple chips, so it
  would likely be faster on its target hardware.
- **YOLO timings are pessimistic:** they go through Ultralytics' per-image `predict()`, including image loading.
  Calling ONNX Runtime directly would be faster.
- **Mirage's ANPR timings** in the first ANPR comparison come from the Colab run; in the deployed-pipeline
  comparison everything was timed on this PC.
- **PaddleOCR 3.8.0 / PaddlePaddle 3.2.2** were used here; the deployed versions are unknown and may read differently.
- **Mirage's name mapping is hand-written.** A Mirage name not in the synonym lists is ignored. The most frequent
  unmapped names are listed in the report, and none of them look like missed matches.
- **Small test sets:** PPE has 60 images and ANPR 65 plates, and some classes have 1–2 boxes, so small differences
  aren't meaningful.
- **No Mirage fine-tuning:** Cactus documents fine-tuning for its other models (Needle, Whistle) but not Mirage, so
  Mirage was tested only as released.

---

## 11. Recommendations and next steps

1. **Keep the existing YOLO detectors** for object, PPE and phone detection. Mirage isn't close on any of them.
   Don't add SAHI to the phone model for now: on this test set it lowers mAP50 (0.560 → 0.518) and is 5–10× slower.
   Re-check it if far-away phones (under ~30 px) become a real use case, ideally with a test set that has more of them.
2. **Keep the deployed PaddleOCR pipeline for ANPR, and add the plate-format correction.** On the detector's crops it
   reads 56 of 65 plates exactly with the correction, against 45 without it (the deployed code only does `strip()`).
   On the same crops fast-plate-ocr (24), EasyOCR (17) and Mirage (11) are well behind. Confirm the PaddleOCR version on the device.
3. **Try Mirage as a second stage, not a detector:**
   - **YOLO + Mirage on crops:** YOLO finds the people, then Mirage answers yes/no questions on each crop
     (helmet? harness?). This would also give the "No-Helmet"-style classes Mirage can't produce as boxes.
   - **Fire & smoke ensemble:** YOLOv11-cls for fire, plus Mirage to confirm or flag smoke.
4. **To speed Mirage up:** request only the sections and fields you need, lower `max_objects` / `max_tokens`, resize
   large images, use `extract()` for yes/no decisions, and call Mirage only on frames a cheap model has flagged.
5. **Fix the test data:**
   - retrain the phone model on the video-level split (`splits/phone/data_video_split.yaml`) and re-score it;
   - add phone-free hard negatives to every phone split, and normal (no fire/smoke) frames to the fire & smoke set,
     to measure false alarms;
   - split the bank-site and PPE data by camera, and check the bank-site test set against its training data (the
     training images aren't on this PC).
6. **Re-test Mirage on its target hardware** (a phone or Apple-silicon Mac) if on-device deployment is the goal.

---

## Licences

| Component | Licence |
|---|---|
| Mirage / cactus-compute | Apache 2.0 |
| Ultralytics (YOLO training and inference) | **AGPL-3.0**: review before closed-source deployment |
| fast-plate-ocr | MIT |
| EasyOCR | Apache 2.0 |
| PaddleOCR / PaddlePaddle | Apache 2.0 |
| SigLIP2 fire classifier | see its Hugging Face model card |
