"""Re-run the deployed ANPR pipeline (india_paddle_lib_cpu/app/anpr.py, unchanged) on this laptop.

Run with the separate PaddleOCR environment:
  .venv_paddle/Scripts/python benchmark/run_paddle_pipeline.py

  (a) full pipeline: NumberPlateRecognizerONNX.detect() on each of the 100 benchmark frames
      (annotation overlays erased, as for Mirage) -> detector boxes, PaddleOCR text, latency.
  (b) OCR-only: PaddleOCR on the SAME exact detector crops Mirage read
      ("ANPR Benchmarking/det_crops_pipeline"), with the deployed lang="japan" and with lang="en".
Scored on the 65 verified plates; misses split into detector-missed vs OCR-misread.
Outputs (contain real plate numbers -> local only): mirage_results/anpr/pipeline/paddle_local/
"""
from __future__ import annotations

import contextlib
import csv
import io
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parent))
from anpr_annotations import ANNOTATIONS  # noqa: E402
from make_anpr_comparison import edit_distance, plate_fix  # noqa: E402
from run_anpr_ocr import IMAGES, SRC, clean_text, erase_overlays  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
PIPE = ROOT / "india_paddle_lib_cpu"
sys.path.insert(0, str(PIPE / "app"))
OUT = ROOT / "mirage_results" / "anpr" / "pipeline" / "paddle_local"
CROPS = SRC / "det_crops_pipeline"
MIRAGE = ROOT / "mirage_results" / "anpr" / "pipeline" / "pipeline" / "per_plate.csv"


def iou(a, b):
    iw = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = iw * ih
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def quiet(fn, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*a, **k)


def paddle_text(reader, bgr):
    res = reader.predict(bgr)
    texts = res[0].get("rec_texts", []) if res and len(res) else []
    return " ".join(texts).strip()


def score(rows, key):
    n = len(rows)
    det = [r for r in rows if r.get(key) is not None]
    exact = sum(r[key] == r["truth"] for r in det)
    near = sum(edit_distance(r[key], r["truth"]) <= 1 for r in det)
    cer = np.mean([edit_distance(r[key], r["truth"]) / len(r["truth"]) if r.get(key) is not None else 1.0
                   for r in rows])
    return {"plates": n, "detector_found": len(det), "exact": exact, "within_1_char": near,
            "wrong_detector_missed": n - len(det), "wrong_ocr_misread": len(det) - exact,
            "empty_reads": sum(not r[key] for r in det), "mean_cer": round(float(cer), 3)}


def main():
    from anpr import NumberPlateRecognizerONNX
    from paddleocr import PaddleOCR

    rec = quiet(NumberPlateRecognizerONNX, str(PIPE / "anpr.onnx"))
    plates = [(r["image_name"], int(r["box_number"]), r["plate_text"])
              for r in csv.DictReader(open(SRC / "crop_ocr.csv", encoding="utf-8-sig"))]

    # ---- (a) full pipeline on every benchmark frame ----
    names = sorted(ANNOTATIONS)
    full, wall = {}, []
    warm = np.zeros((640, 640, 3), np.uint8)
    quiet(rec.detect, warm)
    for i, name in enumerate(names):
        _, size, boxes = ANNOTATIONS[name]
        with Image.open(IMAGES / name) as im:
            clean = erase_overlays(ImageOps.exif_transpose(im).convert("RGB"), boxes)
        frame = cv2.cvtColor(np.asarray(clean), cv2.COLOR_RGB2BGR)
        t = time.perf_counter()
        r = quiet(rec.detect, frame)
        wall.append((time.perf_counter() - t) * 1000)
        full[name] = r
        if i % 10 == 0:
            print(f"  pipeline {i + 1}/{len(names)}  {wall[-1]:.0f} ms", flush=True)

    rows = []
    for name, box_no, truth in plates:
        gt = next(b[3] for b in ANNOTATIONS[name][2] if b[0] == box_no)
        dets = full[name]["detections"]
        best = max(dets, key=lambda d: iou(d["bbox"], gt), default=None)
        ok = best is not None and iou(best["bbox"], gt) >= 0.5
        raw = clean_text(best["ocr_post"] or best["ocr_raw"] or "") if ok else None
        rows.append({"image_name": name, "box_number": box_no, "truth": truth,
                     "det_iou": round(iou(best["bbox"], gt), 3) if best else 0.0,
                     "full_pipeline_raw": raw, "full_pipeline_fixed": plate_fix(raw) if ok else None})

    # ---- (b) PaddleOCR alone on Mirage's exact crops ----
    readers = {"japan": rec.reader,
               "en": quiet(PaddleOCR, use_doc_orientation_classify=False, use_doc_unwarping=False,
                           use_textline_orientation=False, lang="en", device="cpu")}
    crop_ms = {}
    for lang, reader in readers.items():
        quiet(paddle_text, reader, np.full((48, 160, 3), 255, np.uint8))  # warm-up
        ms = []
        for r in rows:
            p = CROPS / f"{Path(r['image_name']).stem}__{r['box_number']}.png"
            bgr = cv2.cvtColor(np.asarray(Image.open(p).convert("RGB")), cv2.COLOR_RGB2BGR)
            t = time.perf_counter()
            txt = clean_text(quiet(paddle_text, reader, bgr))
            ms.append((time.perf_counter() - t) * 1000)
            r[f"crop_paddle_{lang}_raw"], r[f"crop_paddle_{lang}_fixed"] = txt, plate_fix(txt)
        crop_ms[lang] = round(float(np.median(ms)), 1)
        print(f"  crop OCR lang={lang}: median {crop_ms[lang]} ms/crop", flush=True)

    # Mirage on the same crops (from run_anpr_pipeline.py --crop-mode pipeline)
    if MIRAGE.exists():
        m = {(r["image_name"], int(r["box_number"])): r for r in csv.DictReader(open(MIRAGE, encoding="utf-8"))}
        for r in rows:
            mr = m.get((r["image_name"], r["box_number"]), {})
            r["mirage_raw"], r["mirage_fixed"] = mr.get("mirage_raw", ""), mr.get("mirage_fixed", "")

    keys = [k for k in rows[0] if k.endswith(("_raw", "_fixed"))]
    summary = {k: score(rows, k) for k in keys}
    det_ms = [v["latency"] for v in full.values()]
    timing = {"machine": "Intel Core i5-1135G7, 4C/8T, 7.8 GB RAM, Windows 11, CPU only",
              "full_pipeline_median_ms_per_image_wall": round(float(np.median(wall)), 1),
              "full_pipeline_median_ms_per_image_internal": round(float(np.median(det_ms)), 1),
              "paddle_ocr_median_ms_per_crop": crop_ms}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps({"models": summary, "timing": timing}, indent=2))
    (OUT / "full_pipeline_predictions.json").write_text(json.dumps(full, indent=1, default=float))
    with open(OUT / "per_plate.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for k, v in summary.items():
        print(f"  {k:28s} exact {v['exact']:2d}/{v['plates']}  <=1 char {v['within_1_char']:2d}  "
              f"det-miss {v['wrong_detector_missed']}  ocr-miss {v['wrong_ocr_misread']}  "
              f"empty {v['empty_reads']}  CER {v['mean_cer']}")
    print(json.dumps(timing, indent=1))


if __name__ == "__main__":
    os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
    main()
