"""Gate open/closed as an image-level decision (object_detection test set).

Mirage does not localise these gates as objects (it calls the full-frame gate a
"metal sheet" / "carpet"), so box AP is 0. This asks the question the way a
VLM is meant to be asked: "is the gate open or closed?" on the whole frame,
and compares with YOLO's highest-confidence gate box on the same images.

  python benchmark/run_gate_state.py
"""
from __future__ import annotations

import json
import time

import numpy as np
from PIL import Image

from common import RESULTS, TASKS, load_gt_coco, save_json

OPEN, CLOSED = 10, 11


def metrics(rows, key):
    out = {"n": len(rows), "accuracy": float(np.mean([r[key] == r["gt"] for r in rows]))}
    for s in ("open", "closed"):
        tp = sum(r[key] == s and r["gt"] == s for r in rows)
        fp = sum(r[key] == s and r["gt"] != s for r in rows)
        fn = sum(r[key] != s and r["gt"] == s for r in rows)
        p = tp / (tp + fp) if tp + fp else 0.0
        rc = tp / (tp + fn) if tp + fn else 0.0
        out[s] = {"precision": p, "recall": rc, "f1": 2 * p * rc / (p + rc) if p + rc else 0.0}
    out["macro_f1"] = (out["open"]["f1"] + out["closed"]["f1"]) / 2
    return out


def main():
    import cactus
    task = "object_detection"
    gt = load_gt_coco(task)
    states = {}
    for a in gt["annotations"]:
        if a["category_id"] in (OPEN, CLOSED):
            states.setdefault(a["image_id"], set()).add("open" if a["category_id"] == OPEN else "closed")
    imgs = [im for im in gt["images"] if len(states.get(im["id"], ())) == 1]

    yolo_dets = json.loads((RESULTS / task / "yolo" / "predictions.json").read_text())
    best = {}
    for d in yolo_dets:
        if d["category_id"] in (OPEN, CLOSED) and d["score"] > best.get(d["image_id"], (0, None))[0]:
            best[d["image_id"]] = (d["score"], "open" if d["category_id"] == OPEN else "closed")

    m = cactus.Mirage()
    rows, lat = [], []
    for im in imgs:
        img = Image.open(TASKS[task]["images"] / im["file_name"]).convert("RGB")
        t = time.perf_counter()
        f = m.extract(img, {"gate": {"enum": ["open", "closed"]}})
        lat.append(time.perf_counter() - t)
        probs = f["form"]["gate"]["probabilities"]
        rows.append({"file_name": im["file_name"], "gt": next(iter(states[im["id"]])),
                     "mirage": "open" if probs.get("open", 0) >= probs.get("closed", 0) else "closed",
                     "mirage_probs": probs, "yolo": best.get(im["id"], (0, "none"))[1]})
    out = {"n_images_with_single_gate_state": len(rows),
           "gt_distribution": {s: sum(r["gt"] == s for r in rows) for s in ("open", "closed")},
           "yolo": metrics(rows, "yolo"), "mirage": metrics(rows, "mirage"),
           "mirage_median_latency_ms_cpu": float(np.median(lat) * 1000)}
    save_json(rows, RESULTS / task / "gate_state" / "predictions.json")
    save_json(out, RESULTS / task / "gate_state" / "metrics.json")
    print(json.dumps({k: v for k, v in out.items()}, indent=1))


if __name__ == "__main__":
    main()
