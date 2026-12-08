# Mirage vs. pretrained baselines — benchmark

Results: `../mirage_results/COMPARISON.md` (plus `detection_comparison.csv`, `fire_smoke_comparison.csv`,
and per-model `predictions.json` / `metrics.json` / Mirage `raw_outputs.json` under `../mirage_results/<task>/<model>/`).

## Setup (Windows, CPU)
```powershell
py -3.11 -m venv .venv
.venv\Scripts\python -m pip install -r benchmark\requirements.txt
$env:CACTUS_TELEMETRY = "0"   # Mirage weights + engine download from Hugging Face on first use
```

## Re-run everything (from the mirage_experiments folder)
```powershell
.venv\Scripts\python benchmark\run_detection.py --task object_detection --model yolo
.venv\Scripts\python benchmark\run_detection.py --task ppe --model yolo
.venv\Scripts\python benchmark\run_detection.py --task object_detection --model mirage --no-keywords --conf -1
.venv\Scripts\python benchmark\run_detection.py --task ppe --model mirage --conf -1
.venv\Scripts\python benchmark\run_gate_state.py
.venv\Scripts\python benchmark\run_firesmoke.py --model yolov11_cls
.venv\Scripts\python benchmark\run_firesmoke.py --model siglip2_classifier
.venv\Scripts\python benchmark\run_firesmoke.py --model mirage
.venv\Scripts\python benchmark\make_report.py
```

## Notes
- Both `best.onnx` files are YOLOv10m according to their ONNX metadata.
- Mirage returns boxes normalised to 0–1000 with free-text names; `common.py` maps those names to dataset
  classes (`MIRAGE_SYNONYMS`). Negative/attribute classes (No-Shoes, No-Goggles, ...) have no Mirage equivalent → N/A.
- Fire/smoke YOLOv11-cls: the original notebook mapped the checkpoint's `'No fire'` label to `fire`
  (substring match), inflating its accuracy to 0.820. This script treats `No fire` as `normal`.

## ANPR (plate OCR)
```powershell
.venv\Scripts\python benchmark\run_anpr_ocr.py            # fast-plate-ocr + EasyOCR on the same 65 crops Mirage read
.venv\Scripts\python benchmark\make_anpr_comparison.py    # -> mirage_results\anpr\*.csv
```
Mirage's own results come from the Colab run in `ANPR Benchmarking/` (crop_ocr.csv, raw_outputs.jsonl).
Every model also gets a `_plate_fixed` variant (Indian plate-format character correction, no ground truth used).

## Mobile phone detection
```powershell
.venv\Scripts\python benchmark\run_detection.py --task mobile --model yolo
.venv\Scripts\python benchmark\run_detection.py --task mobile --model mirage --conf -1
```
Uses the full 100-image test split in `..\mob_detection_data\og_data\test` (the split phone_detect_v2 was trained
against; `mobile_poc\test` only holds a partial, mismatched copy). YOLO runs at imgsz 960, as trained.

## ANPR — deployed pipeline vs. Mirage on the detector's crops
```powershell
.venv\Scripts\python benchmark\run_anpr_pipeline.py --crop-mode pipeline --models paddle mirage fast_plate_ocr easyocr   # all readers on the exact detector crops
.venv_paddle\Scripts\python benchmark\run_paddle_pipeline.py              # deployed anpr.py (unchanged), end to end + OCR-only
.venv\Scripts\python benchmark\make_report.py                             # adds the section + anpr_pipeline_summary.csv
```
`.venv_paddle` = separate env with `paddleocr==3.8.0 paddlepaddle==3.2.2 onnxruntime opencv-python`
(PaddlePaddle 3.3.x crashes on Windows CPU in oneDNN).

## Mobile phones with SAHI (tiled inference)
```powershell
.venv\Scripts\python benchmark\run_sahi.py --model yolo --tag yolo_sahi_640                 # 640 px tiles + whole-frame pass
.venv\Scripts\python benchmark\run_sahi.py --model yolo --tag yolo_sahi_640_slices_only --no-full
.venv\Scripts\python benchmark\run_sahi.py --model yolo --tag yolo_sahi_480 --slice 480
.venv\Scripts\python benchmark\run_sahi.py --model yolo --tag yolo_sahi_noslice --slice 0   # same model through SAHI, no tiles
.venv\Scripts\python benchmark\run_sahi.py --model mirage --tag mirage_sahi_640
.venv\Scripts\python benchmark\run_sahi.py --size-report                                   # recall by phone size, all runs
```
Same test set and scoring as run_detection.py. Needs `sahi==0.14.2`.
