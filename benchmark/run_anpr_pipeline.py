"""ANPR pipeline benchmark: deployed plate detector -> crop -> OCR, on the 65 verified plates.

The deployed detector (india_paddle_lib_cpu/anpr.onnx) + PaddleOCR were already run by
india_paddle_lib_cpu/app/main.py; their boxes and text are in output/predictions.json.
This script:
  1. matches each verified plate to a detector box (IoU >= 0.5) -> "detector missed" otherwise,
  2. crops that DETECTOR box (not the hand-drawn box, not the full frame), same margin/upscale as before,
  3. reads the crop with Mirage (describe text) and fast-plate-ocr (reference),
  4. scores Mirage, the deployed PaddleOCR text and fast-plate-ocr on identical boxes,
     splitting every miss into "detector missed / bad crop" vs "OCR misread".

  python benchmark/run_anpr_pipeline.py [--models mirage paddle fast_plate_ocr] [--limit N]

Per-plate CSV contains real plate numbers -> stays local (mirage_results/anpr/ is gitignored).
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

import common  # noqa: F401  (sets CACTUS_TELEMETRY=0)
from anpr_annotations import ANNOTATIONS
from make_anpr_comparison import edit_distance, plate_fix, rejoin
from run_anpr_ocr import IMAGES, SRC, clean_text, erase_overlays

ROOT = Path(__file__).resolve().parent.parent
PIPE = ROOT / "india_paddle_lib_cpu"
OUT = ROOT / "mirage_results" / "anpr" / "pipeline"
CROPS = SRC / "det_crops"
CROP_MODE = "pipeline"  # set from --crop-mode


def iou(a, b):
    iw = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = iw * ih
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def load_plates():
    rows = list(csv.DictReader(open(SRC / "crop_ocr.csv", encoding="utf-8-sig")))
    return [(r["image_name"], int(r["box_number"]), r["plate_text"]) for r in rows]


def match_detector(plates):
    preds = {p["image"]: p["detections"] for p in json.load(open(PIPE / "output/predictions.json"))}
    out = []
    for name, box_no, truth in plates:
        gt_box = next(b[3] for b in ANNOTATIONS[name][2] if b[0] == box_no)
        # "X - Copy.jpg" is byte-identical to "X.jpg"; the pipeline only processed the original
        p = preds.get(name) or preds.get(name.replace(" - Copy", ""))
        dets = p["detections"] if p else []
        best = max(dets, key=lambda d: iou(d["bbox"], gt_box), default=None)
        ov = iou(best["bbox"], gt_box) if best else 0.0
        out.append({"image_name": name, "box_number": box_no, "truth": truth, "gt_box": gt_box,
                    "in_pipeline_output": p is not None, "det": best if ov >= 0.5 else None,
                    "det_iou": round(ov, 3), "det_score": round(best["score"], 3) if best and ov >= 0.5 else None,
                    "pipeline_ms_per_image": round(p["latency"], 1) if p else None})
    return out


def build_crops(items):
    CROPS.mkdir(exist_ok=True)
    cache = {}
    for it in items:
        if not it["det"]:
            continue
        name = it["image_name"]
        if name not in cache:
            _, size, boxes = ANNOTATIONS[name]
            with Image.open(IMAGES / name) as im:
                image = ImageOps.exif_transpose(im).convert("RGB")
            cache = {name: erase_overlays(image, boxes)}  # remove the drawn annotation boxes/captions
        clean = cache[name]
        x, y, X, Y = it["det"]["bbox"]
        if CROP_MODE == "pipeline":
            # exactly what anpr.py hands PaddleOCR: frame[y1:y2, x1:x2], no padding, no resize
            crop = clean.crop((x, y, X, Y))
        else:  # "shrunk_upscaled": the earlier notebook-style crop
            m = min(6, max(2, round(max(clean.size) / 850)))
            crop = clean.crop((x + m, y + m, X - m, Y - m))
            if max(crop.size) < 480:
                s = min(3.0, 480 / max(crop.size))
                crop = crop.resize(tuple(round(v * s) for v in crop.size), Image.Resampling.BICUBIC)
        it["crop_wh"] = f"{crop.width}x{crop.height}"
        it["crop"] = CROPS / f"{Path(name).stem}__{it['box_number']}.png"
        crop.save(it["crop"])


def mirage_reader():
    import cactus
    m = cactus.Mirage()
    m.describe(Image.new("RGB", (128, 128), "white"), sections=["text"], fields=["bbox", "score"])  # warm-up

    def read(path):
        r = m.describe(Image.open(path).convert("RGB"), sections=["text"], fields=["bbox", "score"],
                       max_text_lines=100)
        return rejoin(r.get("text", [])), r
    return read


def fpo_reader():
    from fast_plate_ocr import LicensePlateRecognizer
    m = LicensePlateRecognizer("cct-s-v2-global-model", device="cpu")

    def read(path):
        p = m.run(str(path))[0]
        return clean_text(p.plate if hasattr(p, "plate") else str(p)), None
    return read


def easyocr_reader():
    from run_anpr_ocr import easyocr_reader as base  # same settings as the earlier baseline
    read = base()

    def wrapped(path):
        return read(path), None
    return wrapped


def score(items, key):
    """key -> per-plate predicted text (None if detector missed)."""
    n = len(items)
    det_miss = sum(1 for it in items if not it["det"])
    exact = sum(1 for it in items if it["det"] and it[key] == it["truth"])
    near = sum(1 for it in items if it["det"] and edit_distance(it[key], it["truth"]) <= 1)
    empty = sum(1 for it in items if it["det"] and not it[key])
    cer = np.mean([edit_distance(it[key] or "", it["truth"]) / len(it["truth"]) if it["det"] else 1.0
                   for it in items])
    return {"plates": n, "detector_found": n - det_miss, "exact": exact, "within_1_char": near,
            "wrong_detector_missed": det_miss, "wrong_ocr_misread": n - det_miss - exact,
            "empty_reads": empty, "mean_cer": round(float(cer), 3),
            "exact_rate_given_detected": round(exact / max(n - det_miss, 1), 3)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["paddle", "mirage", "fast_plate_ocr", "easyocr"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--crop-mode", choices=["pipeline", "shrunk_upscaled"], default="pipeline")
    a = ap.parse_args()
    global CROPS, OUT, CROP_MODE
    CROP_MODE = a.crop_mode
    CROPS = SRC / f"det_crops_{a.crop_mode}"
    OUT = OUT / a.crop_mode

    items = match_detector(load_plates())
    if a.limit:
        items = items[:a.limit]
    build_crops(items)
    found = [it for it in items if it["det"]]
    print(f"{len(found)}/{len(items)} verified plates found by the deployed detector (IoU>=0.5)")
    # sanity: every OCR input is a plate-sized crop, never the full frame
    for it in found:
        cw, ch = Image.open(it["crop"]).size
        fw, fh = ANNOTATIONS[it["image_name"]][1]
        assert cw * ch < 0.5 * fw * fh, f"{it['crop']} is not a plate crop"  # close-ups reach ~25%
        if CROP_MODE == "pipeline":
            x, y, X, Y = it["det"]["bbox"]
            assert (cw, ch) == (X - x, Y - y), f"{it['crop']} differs from the detector box"
    sizes = sorted(int(it["crop_wh"].split("x")[0]) for it in found)
    print(f"crop mode={CROP_MODE}: plate crop widths px min {sizes[0]} / median {sizes[len(sizes)//2]} / "
          f"max {sizes[-1]} (full frames are ~1800-4000 px)")

    summary, raw = {}, {}
    if "paddle" in a.models:  # deployed PaddleOCR output, already computed by the pipeline
        for it in items:
            it["paddle_raw"] = clean_text(it["det"]["ocr_post"] or it["det"]["ocr_raw"] or "") if it["det"] else None
            it["paddle_fixed"] = plate_fix(it["paddle_raw"]) if it["det"] else None
        for k in ("paddle_raw", "paddle_fixed"):
            summary[f"deployed_{k}"] = score(items, k)
        summary["deployed_paddle_raw"]["note"] = "latency = whole pipeline per image (detector + PaddleOCR), see timing"
    readers = {"mirage": mirage_reader, "fast_plate_ocr": fpo_reader, "easyocr": easyocr_reader}
    for name in [m for m in a.models if m in readers]:
        read = readers[name]()
        ms = []
        for it in found:
            t = time.perf_counter()
            text, r = read(it["crop"])
            ms.append((time.perf_counter() - t) * 1000)
            it[f"{name}_raw"], it[f"{name}_fixed"] = text, plate_fix(text)
            if r is not None:
                raw[f"{it['image_name']}__{it['box_number']}"] = r
        for it in items:
            if not it["det"]:
                it[f"{name}_raw"] = it[f"{name}_fixed"] = None
        for k in ("raw", "fixed"):
            summary[f"{name}_{k}"] = score(items, f"{name}_{k}")
            summary[f"{name}_{k}"]["median_ms_per_crop"] = round(float(np.median(ms)), 1)
        print(f"{name}: {summary[name + '_fixed']['exact']}/{len(items)} exact (plate-fixed), "
              f"median {np.median(ms):.0f} ms/crop")

    pl = [it["pipeline_ms_per_image"] for it in items if it["pipeline_ms_per_image"]]
    timing = {"deployed_pipeline_median_ms_per_image": round(float(np.median(pl)), 1) if pl else None,
              "note": "pipeline latency is from the earlier main.py run (its machine); Mirage/fast-plate-ocr "
                      "measured here on Intel i5-1135G7 CPU, per crop"}
    OUT.mkdir(parents=True, exist_ok=True)
    # keep results of readers not re-run this time (e.g. add EasyOCR without re-running Mirage)
    old_sum, old_csv = OUT / "summary.json", OUT / "per_plate.csv"
    if old_sum.exists() and old_csv.exists() and not a.limit:
        prev = json.loads(old_sum.read_text())["models"]
        prev_rows = {(r["image_name"], int(r["box_number"])): r for r in csv.DictReader(open(old_csv, encoding="utf-8"))}
        for k, v in prev.items():
            if k not in summary:
                summary[k] = v
                col = k.replace("deployed_", "")
                for it in items:
                    r = prev_rows.get((it["image_name"], it["box_number"]), {})
                    it.setdefault(col, r.get(col) if it["det"] else None)
    (OUT / "summary.json").write_text(json.dumps({"models": summary, "timing": timing}, indent=2))
    if raw:
        (OUT / "mirage_raw_outputs.json").write_text(json.dumps(raw, indent=1))
    cols = ["image_name", "box_number", "truth", "det_iou", "det_score", "crop_wh"] + \
           [k for k in items[0] if k.endswith(("_raw", "_fixed"))]
    with open(OUT / "per_plate.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(items)
    with open(OUT / "summary.csv", "w", newline="", encoding="utf-8") as fh:
        keys = ["model", "plates", "detector_found", "exact", "within_1_char", "wrong_detector_missed",
                "wrong_ocr_misread", "empty_reads", "mean_cer", "exact_rate_given_detected", "median_ms_per_crop"]
        w = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for k, v in summary.items():
            w.writerow({"model": k, **v})
    for k, v in summary.items():
        print(f"  {k:24s} exact {v['exact']:2d}/{v['plates']}  <=1 char {v['within_1_char']:2d}  "
              f"det-miss {v['wrong_detector_missed']}  ocr-miss {v['wrong_ocr_misread']}  CER {v['mean_cer']}")
    print(timing)


if __name__ == "__main__":
    main()
