"""Run open-source OCR baselines on the same plate crops Mirage read.

Crops are rebuilt exactly as in "ANPR Benchmarking/Untitled1.ipynb": annotation
overlays erased, plate box shrunk by a small margin, upscaled to 480 px if
smaller. The 65 plates are the ones listed in crop_ocr.csv (Mirage's run).

  python benchmark/run_anpr_ocr.py              # both baselines
  python benchmark/run_anpr_ocr.py --models fast_plate_ocr

Writes "ANPR Benchmarking/crops/*.png" and "ANPR Benchmarking/baselines/<model>.csv"
(image_name, box_number, predicted_text, ms), which make_anpr_comparison.py picks up.
"""
from __future__ import annotations

import argparse
import csv
import re
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps, ImageStat

from anpr_annotations import ANNOTATIONS

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "ANPR Benchmarking"
IMAGES = SRC / "100 anotated image"
CROPS = SRC / "crops"
BASE = SRC / "baselines"


# ---- crop logic copied from the notebook so every model sees identical pixels ----
def area(b):
    return max(0, b[2] - b[0]) * max(0, b[3] - b[1])


def expand(b, pad, size):
    return max(0, b[0] - pad), max(0, b[1] - pad), min(size[0], b[2] + pad), min(size[1], b[3] + pad)


def erase_overlays(image, annotations):
    clean = image.copy()
    draw = ImageDraw.Draw(clean)
    for _, _, _, (x, y, X, Y), caption in annotations:
        width = max(3, min(9, round(max(image.size) / 650)))
        l, t, r, b = expand(caption, 2, image.size)
        sample = (l, max(0, t - 12), r, t) if t >= 4 else (l, b, r, min(image.height, b + 12))
        fill = tuple(int(v) for v in ImageStat.Stat(image.crop(sample)).median) if area(sample) else (100, 100, 100)
        draw.rectangle((l, t, r - 1, b - 1), fill=fill)
        for line in ((x, y, X, y), (x, Y - 1, X, Y - 1), (x, y, x, Y), (X - 1, y, X - 1, Y)):
            draw.line(line, fill=fill, width=width)
    return clean


def build_crops():
    plates = [(r["image_name"], int(r["box_number"]), r["plate_text"])
              for r in csv.DictReader(open(SRC / "crop_ocr.csv", encoding="utf-8-sig"))]
    CROPS.mkdir(exist_ok=True)
    out, cache = [], {}
    for name, box_no, truth in plates:
        if name not in cache:
            _, size, boxes = ANNOTATIONS[name]
            with Image.open(IMAGES / name) as im:
                image = ImageOps.exif_transpose(im).convert("RGB")
            if image.size != tuple(size):
                raise ValueError(f"{name}: size {image.size} != annotation {size}")
            cache = {name: (image, erase_overlays(image, boxes), boxes)}
        image, clean, boxes = cache[name]
        x, y, X, Y = next(b[3] for b in boxes if b[0] == box_no)
        m = min(6, max(2, round(max(image.size) / 850)))
        crop = clean.crop((x + m, y + m, X - m, Y - m))
        if max(crop.size) < 480:
            s = min(3.0, 480 / max(crop.size))
            crop = crop.resize(tuple(round(v * s) for v in crop.size), Image.Resampling.BICUBIC)
        path = CROPS / f"{Path(name).stem}__{box_no}.png"
        crop.save(path)
        out.append((name, box_no, truth, path))
    return out


def clean_text(t):
    t = re.sub(r"[^A-Z0-9]", "", t.upper())
    return re.sub(r"^IND", "", t)  # the 'IND' badge on Indian plates is not part of the number


# ---- baselines ----
def fast_plate_ocr_reader():
    from fast_plate_ocr import LicensePlateRecognizer
    m = LicensePlateRecognizer("cct-s-v2-global-model", device="cpu")

    def read(path):
        p = m.run(str(path))[0]
        return clean_text(p.plate if hasattr(p, "plate") else str(p))
    return read


def easyocr_reader():
    import easyocr
    r = easyocr.Reader(["en"], gpu=False, verbose=False)

    def read(path):
        res = r.readtext(str(path), allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789", detail=1)
        # two-line plates: read top line first, then left to right
        lines = sorted(res, key=lambda d: (round(min(p[1] for p in d[0]) / 40), min(p[0] for p in d[0])))
        return clean_text("".join(d[1] for d in lines if d[2] > 0.1))
    return read


READERS = {"fast_plate_ocr": fast_plate_ocr_reader, "easyocr": easyocr_reader}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=list(READERS), choices=list(READERS))
    a = ap.parse_args()
    crops = build_crops()
    print(f"{len(crops)} plate crops written to {CROPS}")
    BASE.mkdir(exist_ok=True)
    for name in a.models:
        read = READERS[name]()
        read(crops[0][3])  # warm-up
        rows, hits = [], 0
        for img, box, truth, path in crops:
            t = time.perf_counter()
            pred = read(path)
            ms = (time.perf_counter() - t) * 1000
            hits += pred == truth
            rows.append({"image_name": img, "box_number": box, "predicted_text": pred, "ms": round(ms, 2)})
        with open(BASE / f"{name}.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"{name}: {hits}/{len(crops)} exact, median {np.median([r['ms'] for r in rows]):.1f} ms/crop")


if __name__ == "__main__":
    main()
