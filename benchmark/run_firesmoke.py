"""Fire & smoke: re-run the notebook's pretrained classifiers and compare Mirage.

  python benchmark/run_firesmoke.py --model yolov11_cls|siglip2_classifier|mirage

Ground truth (same rule as firesmoke_classifier_comparison.ipynb): image has a
fire box -> "fire", else smoke box -> "smoke". All 150 images are positives, so
this measures fire-vs-smoke discrimination; "hazard_recall" additionally counts
any fire OR smoke prediction as a correct alarm.

Mirage is also scored as a fire/smoke box detector against the COCO boxes
(mAP50 / mAP50-95), which the two classifiers cannot do.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
from PIL import Image

from common import RESULTS, ROOT, evaluate_detections, save_json

FS = ROOT / "fire&smoke/input"
CLASSES = ["fire", "smoke"]


def load():
    coco = json.loads((FS / "annotations/instances.json").read_text())
    cat = {c["id"]: c["name"].lower() for c in coco["categories"]}
    by_img = {}
    for a in coco["annotations"]:
        by_img.setdefault(a["image_id"], set()).add(cat[a["category_id"]])
    samples = []
    for im in coco["images"]:
        present = by_img.get(im["id"], set())
        label = "fire" if "fire" in present else "smoke" if "smoke" in present else None
        if label:
            samples.append({"id": im["id"], "file_name": im["file_name"], "label": label})
    return coco, samples


def normalize(raw):
    raw = raw.lower()
    for c in CLASSES:
        if c in raw and not raw.startswith("no"):
            return c
    return "normal"


def build(model_name):
    if model_name == "yolov11_cls":
        from huggingface_hub import hf_hub_download
        from ultralytics import YOLO
        m = YOLO(hf_hub_download("OceanCV/Fire_Detection", "Fire_detection.pt"))
        names = m.names

        def fn(img):
            r = m.predict(img, verbose=False, device="cpu")[0]
            return normalize(names[int(r.probs.top1)]), float(r.probs.top1conf)
        return fn
    if model_name == "siglip2_classifier":
        import torch
        from transformers import AutoImageProcessor, SiglipForImageClassification
        repo = "prithivMLmods/Fire-Detection-Siglip2"
        m = SiglipForImageClassification.from_pretrained(repo).eval()
        proc = AutoImageProcessor.from_pretrained(repo)
        id2 = {int(k): v.lower() for k, v in m.config.id2label.items()}

        def fn(img):
            with torch.no_grad():
                p = torch.softmax(m(**proc(images=img, return_tensors="pt")).logits, -1)[0]
            i = int(p.argmax())
            return normalize(id2[i]), float(p[i])
        return fn
    if model_name == "mirage":
        import cactus
        m = cactus.Mirage()

        def fn(img):
            f = m.extract(img, {"scene": {"enum": ["fire", "smoke", "normal"]}})
            probs = {k: v for k, v in f["form"]["scene"]["probabilities"].items() if k != "-"}
            lab = max(probs, key=probs.get)
            return lab, float(probs[lab])
        fn.model = m
        return fn
    raise ValueError(model_name)


def classification_metrics(log):
    per = {}
    for c in CLASSES:
        tp = sum(1 for r in log if r["pred"] == c and r["gt"] == c)
        fp = sum(1 for r in log if r["pred"] == c and r["gt"] != c)
        fn = sum(1 for r in log if r["gt"] == c and r["pred"] != c)
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        per[c] = {"precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0, "tp": tp, "fp": fp, "fn": fn}
    n = len(log)
    return {
        "per_class": per,
        "accuracy": sum(r["pred"] == r["gt"] for r in log) / n,
        "mean_precision": float(np.mean([per[c]["precision"] for c in CLASSES])),
        "mean_recall": float(np.mean([per[c]["recall"] for c in CLASSES])),
        "mean_f1": float(np.mean([per[c]["f1"] for c in CLASSES])),
        "hazard_recall": sum(r["pred"] in CLASSES for r in log) / n,
        "pred_distribution": {k: sum(r["pred"] == k for r in log) for k in CLASSES + ["normal"]},
    }


def mirage_detection(model, coco):
    dets = []
    for im in coco["images"]:
        img = Image.open(FS / "images" / im["file_name"]).convert("RGB")
        W, H = img.size
        # engine-default conf: it beat conf=0.05 on both detection ablations
        r = model.describe(img, sections=["objects"], fields=["bbox", "score"], max_objects=100,
                           keywords=["fire", "smoke", "flame"])
        for o in r.get("objects", []):
            n = o["name"].lower()
            cid = 0 if any(w in n for w in ("fire", "flame", "blaze")) else 1 if "smoke" in n else None
            if cid is None:
                continue
            x1, y1, x2, y2 = o["bbox"]
            dets.append({"image_id": im["id"], "category_id": cid, "score": float(o.get("score", 0.5)),
                         "bbox": [x1 * W / 1000, y1 * H / 1000, (x2 - x1) * W / 1000, (y2 - y1) * H / 1000]})
    gt = {"images": coco["images"], "categories": coco["categories"],
          "annotations": [{**a, "id": i + 1} for i, a in enumerate(coco["annotations"])]}
    return dets, evaluate_detections(gt, dets)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["yolov11_cls", "siglip2_classifier", "mirage"], required=True)
    a = ap.parse_args()
    coco, samples = load()
    fn = build(a.model)
    fn(Image.open(FS / "images" / samples[0]["file_name"]).convert("RGB"))  # warm-up

    log, lat = [], []
    for s in samples:
        img = Image.open(FS / "images" / s["file_name"]).convert("RGB")
        t = time.perf_counter()
        pred, conf = fn(img)
        lat.append(time.perf_counter() - t)
        log.append({"file_name": s["file_name"], "gt": s["label"], "pred": pred, "confidence": conf})
    lat_ms = np.array(lat) * 1000
    out = {"model": a.model, "n_images": len(log), "classification": classification_metrics(log),
           "timing_cpu": {"mean_latency_ms": float(lat_ms.mean()), "median_latency_ms": float(np.median(lat_ms)),
                          "fps": float(1000 / lat_ms.mean())}}
    if a.model == "mirage":
        dets, out["detection"] = mirage_detection(fn.model, coco)
        save_json(dets, RESULTS / "fire_smoke" / a.model / "detections.json")
    d = RESULTS / "fire_smoke" / a.model
    save_json(log, d / "predictions.json")
    save_json(out, d / "metrics.json")
    c = out["classification"]
    print(f"[fire_smoke/{a.model}] acc={c['accuracy']:.3f} meanP={c['mean_precision']:.3f} "
          f"meanR={c['mean_recall']:.3f} meanF1={c['mean_f1']:.3f} hazard_recall={c['hazard_recall']:.3f} "
          f"preds={c['pred_distribution']} | {out['timing_cpu']['mean_latency_ms']:.0f} ms/img")
    for k, v in c["per_class"].items():
        print(f"   {k:6s} P={v['precision']:.3f} R={v['recall']:.3f} F1={v['f1']:.3f} (tp={v['tp']} fp={v['fp']} fn={v['fn']})")
    if "detection" in out:
        dm = out["detection"]["mean"]
        print(f"   Mirage boxes: mAP50={dm['map50']:.3f} mAP50-95={dm['map50_95']:.3f} P={dm['precision']:.3f} R={dm['recall']:.3f}")


if __name__ == "__main__":
    main()
