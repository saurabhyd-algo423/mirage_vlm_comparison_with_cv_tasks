"""Shared helpers: dataset loading, Mirage label mapping, detection metrics.

Every model (YOLO ONNX baselines and Mirage) is scored by the SAME code here, so
numbers are directly comparable:
  * mAP50 / mAP50-95  -> pycocotools COCOeval (101-point interpolated AP)
  * P / R / F1        -> greedy IoU>=0.5 matching, reported at the confidence
                         threshold that maximises F1 for each class (the same
                         convention Ultralytics uses for its P/R columns)
"""
from __future__ import annotations

import contextlib
import io
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "mirage_results"

os.environ.setdefault("CACTUS_TELEMETRY", "0")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

# --------------------------------------------------------------------------- #
# Datasets
# --------------------------------------------------------------------------- #
TASKS = {
    "object_detection": {
        "images": ROOT / "object_detection/test/images",
        "labels": ROOT / "object_detection/test/labels",
        "onnx": ROOT / "object_detection/best.onnx",
        "names": ["person", "supine person", "helmet", "no helmet", "car", "bicycle", "truck",
                  "motorbike", "backpack", "handbag", "gate open", "gate closed", "fork lift", "others"],
    },
    "ppe": {
        "images": ROOT / "ppe_experiment/ppe/Test/images",
        "labels": ROOT / "ppe_experiment/ppe/Test/labels",
        "onnx": ROOT / "ppe_experiment/ppe/best.onnx",
        "names": ["Person", "Helmet", "No-Helmet", "Shoes", "No-Shoes", "Goggles", "No-Goggles", "Harness"],
    },
    # Full 100-image test split of the dataset phone_detect_v2 was trained on (the old mobile_poc/test
    # folder held only a partial, mismatched copy of it and has been removed).
    "mobile": {
        "images": ROOT.parent / "mob_detection_data/og_data/test/images",
        "labels": ROOT.parent / "mob_detection_data/og_data/test/labels",
        "onnx": ROOT / "mobile_poc/runs/detect/phone_detect_v2/weights/best.pt",  # YOLO11s .pt
        "imgsz": 960,  # trained at 960
        "names": ["phone"],
    },
}

# Mirage is open-vocabulary: it returns free-text object names. These tables map
# the names it produces onto the dataset's class ids. Classes absent here
# ("no helmet", "No-Shoes", "supine person", "others", ...) are attribute /
# negative classes Mirage has no way to emit, and are reported as N/A for it.
MIRAGE_SYNONYMS = {
    "object_detection": {
        0: ["person", "man", "woman", "people", "worker", "pedestrian", "boy", "girl", "child",
            "guard", "security guard", "human"],
        2: ["helmet", "hard hat", "hardhat", "safety helmet"],
        4: ["car", "suv", "van", "taxi", "sedan", "jeep"],
        5: ["bicycle", "bike", "cycle"],
        6: ["truck", "lorry", "pickup truck", "tanker"],
        7: ["motorbike", "motorcycle", "scooter", "moped"],
        8: ["backpack", "rucksack"],
        9: ["handbag", "purse", "bag"],
        "gate": ["gate", "door", "barrier", "shutter", "sliding gate", "metal gate", "iron gate"],
        12: ["forklift", "fork lift"],
    },
    "ppe": {
        0: ["person", "man", "woman", "worker", "people", "human", "construction worker"],
        1: ["helmet", "hard hat", "hardhat", "safety helmet"],
        3: ["shoe", "shoes", "boot", "boots", "footwear", "sneaker", "sneakers", "safety shoes"],
        5: ["goggles", "safety goggles", "glasses", "safety glasses", "eyewear", "sunglasses", "spectacles"],
        7: ["harness", "safety harness", "fall arrest harness", "belt", "safety belt", "strap", "straps"],
    },
    "mobile": {
        0: ["phone", "mobile phone", "cell phone", "cellphone", "smartphone", "mobile", "iphone",
            "telephone", "smart phone"],
    },
}
# Prompt words passed to Mirage's `keywords` to bias its vocabulary.
MIRAGE_KEYWORDS = {
    "object_detection": ["person", "gate", "motorbike", "car", "truck", "bicycle", "helmet",
                         "forklift", "backpack", "handbag"],
    "ppe": ["person", "helmet", "shoes", "goggles", "safety harness"],
    "mobile": ["phone", "mobile phone", "smartphone"],
}
GATE_CLASSES = {"open": 10, "closed": 11}  # object_detection only


def mirage_classes(task):
    ids = {k for k in MIRAGE_SYNONYMS[task] if isinstance(k, int)}
    if task == "object_detection":
        ids |= set(GATE_CLASSES.values())
    return sorted(ids)


def mirage_name_to_class(task, name):
    n = name.lower().strip()
    for cid, words in MIRAGE_SYNONYMS[task].items():
        if n in words or any(n == w or n.endswith(" " + w) for w in words):
            return cid
    return None


def list_images(task):
    return sorted(p for p in TASKS[task]["images"].iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})


def load_gt_coco(task):
    """YOLO txt labels -> COCO ground-truth dict."""
    cfg = TASKS[task]
    images, anns = [], []
    for i, p in enumerate(list_images(task)):
        w, h = Image.open(p).size
        images.append({"id": i, "file_name": p.name, "width": w, "height": h})
        lp = cfg["labels"] / (p.stem + ".txt")
        if not lp.exists():
            continue
        for line in lp.read_text().splitlines():
            parts = line.split()
            if len(parts) < 5:
                continue
            c, cx, cy, bw, bh = int(parts[0]), *map(float, parts[1:5])
            x, y, ww, hh = (cx - bw / 2) * w, (cy - bh / 2) * h, bw * w, bh * h
            anns.append({"id": len(anns) + 1, "image_id": i, "category_id": c,
                         "bbox": [x, y, ww, hh], "area": ww * hh, "iscrowd": 0})
    cats = [{"id": i, "name": n} for i, n in enumerate(cfg["names"])]
    return {"images": images, "annotations": anns, "categories": cats}


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def _iou_xywh(a, b):
    ax2, ay2, bx2, by2 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
    iw = max(0.0, min(ax2, bx2) - max(a[0], b[0]))
    ih = max(0.0, min(ay2, by2) - max(a[1], b[1]))
    inter = iw * ih
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def _pr_at_best_f1(gt, dets, cid):
    """Greedy IoU>=0.5 matching per image; return P/R/F1/conf at max-F1 threshold."""
    gts = {}
    for a in gt["annotations"]:
        if a["category_id"] == cid:
            gts.setdefault(a["image_id"], []).append(a["bbox"])
    n_gt = sum(len(v) for v in gts.values())
    ds = sorted((d for d in dets if d["category_id"] == cid), key=lambda d: -d["score"])
    if n_gt == 0:
        return None
    used = {k: [False] * len(v) for k, v in gts.items()}
    tp = []
    for d in ds:
        best, bj = 0.5, -1
        for j, g in enumerate(gts.get(d["image_id"], [])):
            if used[d["image_id"]][j]:
                continue
            iou = _iou_xywh(d["bbox"], g)
            if iou >= best:
                best, bj = iou, j
        if bj >= 0:
            used[d["image_id"]][bj] = True
        tp.append(1 if bj >= 0 else 0)
    if not tp:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0, "conf": None, "n_gt": n_gt, "tp": 0, "fp": 0}
    ctp = np.cumsum(tp)
    cfp = np.cumsum(1 - np.array(tp))
    prec = ctp / (ctp + cfp)
    rec = ctp / n_gt
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-9)
    k = int(np.argmax(f1))
    return {"precision": float(prec[k]), "recall": float(rec[k]), "f1": float(f1[k]),
            "conf": float(ds[k]["score"]), "n_gt": n_gt, "tp": int(ctp[k]), "fp": int(cfp[k])}


def evaluate_detections(gt, dets, class_ids=None):
    """Returns per-class + mean metrics. `class_ids` restricts the mean (and the
    per-class table) to those classes; only classes with GT instances count."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    present = sorted({a["category_id"] for a in gt["annotations"]})
    classes = [c for c in present if class_ids is None or c in class_ids]
    names = {c["id"]: c["name"] for c in gt["categories"]}

    with contextlib.redirect_stdout(io.StringIO()):
        cg = COCO()
        cg.dataset = json.loads(json.dumps(gt))
        cg.createIndex()
        per = {}
        if dets:
            cd = cg.loadRes([dict(d) for d in dets])
            ev = COCOeval(cg, cd, "bbox")
            ev.params.catIds = classes
            ev.params.maxDets = [1, 10, 300]
            ev.evaluate(); ev.accumulate()
            prec = ev.eval["precision"]  # [T, R, K, A, M]
    for k, c in enumerate(classes):
        if dets:
            p = prec[:, :, k, 0, -1]
            ap5095 = float(np.mean(p[p > -1])) if (p > -1).any() else 0.0
            p50 = prec[0, :, k, 0, -1]
            ap50 = float(np.mean(p50[p50 > -1])) if (p50 > -1).any() else 0.0
        else:
            ap50 = ap5095 = 0.0
        pr = _pr_at_best_f1(gt, dets, c)
        per[names[c]] = {"class_id": c, "map50": ap50, "map50_95": ap5095, **pr}
    mean = {m: float(np.mean([v[m] for v in per.values()])) if per else 0.0
            for m in ("map50", "map50_95", "precision", "recall", "f1")}
    return {"classes": per, "mean": mean}


def save_json(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2))
