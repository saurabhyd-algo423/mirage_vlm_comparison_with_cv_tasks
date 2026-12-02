"""Run a detector on a test set and score it.

  python benchmark/run_detection.py --task object_detection --model yolo
  python benchmark/run_detection.py --task ppe --model mirage

Outputs to mirage_results/<task>/<model>/: predictions.json, metrics.json
"""
from __future__ import annotations

import argparse
import time

import numpy as np
from PIL import Image

from common import (GATE_CLASSES, MIRAGE_KEYWORDS, RESULTS, TASKS, evaluate_detections, list_images,
                    load_gt_coco, mirage_classes, mirage_name_to_class, save_json)


def run_yolo(task, gt):
    from ultralytics import YOLO
    model = YOLO(str(TASKS[task]["onnx"]), task="detect")
    dets, lat = [], []
    for im in gt["images"]:
        path = TASKS[task]["images"] / im["file_name"]
        t = time.perf_counter()
        r = model.predict(str(path), conf=0.001, iou=0.7, imgsz=TASKS[task].get("imgsz", 640), max_det=300,
                          verbose=False, device="cpu")[0]
        lat.append(time.perf_counter() - t)
        for (x1, y1, x2, y2), s, c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), r.boxes.cls.tolist()):
            dets.append({"image_id": im["id"], "category_id": int(c), "score": float(s),
                         "bbox": [x1, y1, x2 - x1, y2 - y1]})
    return dets, lat, {}


def run_mirage(task, gt, use_keywords=True, conf=0.05, tag="mirage"):
    import cactus
    m = cactus.Mirage()
    dets, lat, raw, unmapped = [], [], {}, {}
    for im in gt["images"]:
        path = TASKS[task]["images"] / im["file_name"]
        img = Image.open(path).convert("RGB")
        W, H = img.size
        t = time.perf_counter()
        opts = {"conf": conf} if conf is not None else {}
        r = m.describe(img, sections=["objects"], fields=["bbox", "score"], max_objects=100,
                       keywords=MIRAGE_KEYWORDS[task] if use_keywords else None, **opts)
        for o in r.get("objects", []):
            x1, y1, x2, y2 = o["bbox"]  # normalised 0..1000
            box = [x1 * W / 1000, y1 * H / 1000, (x2 - x1) * W / 1000, (y2 - y1) * H / 1000]
            if box[2] <= 0 or box[3] <= 0:
                continue
            cid = mirage_name_to_class(task, o["name"])
            score = float(o.get("score", 0.5))
            if cid == "gate":
                # Mirage only says "gate"; ask it open-vs-closed on the gate crop.
                crop = img.crop((int(box[0]), int(box[1]), int(box[0] + box[2]), int(box[1] + box[3])))
                if crop.width < 8 or crop.height < 8:
                    continue
                f = m.extract(crop, {"gate": {"enum": ["open", "closed"]}})
                probs = f["form"]["gate"]["probabilities"]
                state = "open" if probs.get("open", 0) >= probs.get("closed", 0) else "closed"
                cid = GATE_CLASSES[state]
                score *= probs[state] / max(probs.get("open", 0) + probs.get("closed", 0), 1e-9)
            if cid is None:
                unmapped[o["name"]] = unmapped.get(o["name"], 0) + 1
                continue
            dets.append({"image_id": im["id"], "category_id": cid, "score": score, "bbox": box})
        lat.append(time.perf_counter() - t)
        raw[im["file_name"]] = r
    extra = {"unmapped_names_top": dict(sorted(unmapped.items(), key=lambda kv: -kv[1])[:40])}
    save_json(raw, RESULTS / task / tag / "raw_outputs.json")
    return dets, lat, extra


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=list(TASKS), required=True)
    ap.add_argument("--model", choices=["yolo", "mirage"], required=True)
    ap.add_argument("--no-keywords", action="store_true", help="Mirage: do not pass the class-name vocabulary bias")
    ap.add_argument("--conf", type=float, default=0.05, help="Mirage score threshold (<0 = engine default)")
    ap.add_argument("--limit", type=int, default=0, help="evaluate only the first N images (ablation)")
    ap.add_argument("--tag", default=None, help="output sub-folder name (default: model name)")
    a = ap.parse_args()
    tag = a.tag or a.model

    gt = load_gt_coco(a.task)
    if a.limit:
        keep = {im["id"] for im in gt["images"][:a.limit]}
        gt["images"] = [im for im in gt["images"] if im["id"] in keep]
        gt["annotations"] = [x for x in gt["annotations"] if x["image_id"] in keep]
    if a.model == "yolo":
        dets, lat, extra = run_yolo(a.task, gt)
    else:
        dets, lat, extra = run_mirage(a.task, gt, use_keywords=not a.no_keywords,
                                      conf=None if a.conf < 0 else a.conf, tag=tag)
        extra["mirage_config"] = {"keywords": not a.no_keywords, "conf": a.conf, "limit": a.limit}
    lat_ms = np.array(lat) * 1000
    timing = {"n_images": len(lat), "mean_latency_ms": float(lat_ms.mean()),
              "median_latency_ms": float(np.median(lat_ms)), "fps": float(1000 / lat_ms.mean())}

    out = {"task": a.task, "model": tag, "timing_cpu": timing, **extra,
           "all_classes": evaluate_detections(gt, dets),
           "mirage_comparable_classes": evaluate_detections(gt, dets, set(mirage_classes(a.task)))}
    d = RESULTS / a.task / tag
    save_json(dets, d / "predictions.json")
    save_json(out, d / "metrics.json")
    m = out["all_classes"]
    print(f"[{a.task}/{tag}] mAP50={m['mean']['map50']:.3f} mAP50-95={m['mean']['map50_95']:.3f} "
          f"P={m['mean']['precision']:.3f} R={m['mean']['recall']:.3f} | {timing['mean_latency_ms']:.0f} ms/img")
    for n, v in m["classes"].items():
        print(f"   {n:14s} n={v['n_gt']:4d} AP50={v['map50']:.3f} AP50-95={v['map50_95']:.3f} "
              f"P={v['precision']:.3f} R={v['recall']:.3f}")


if __name__ == "__main__":
    main()
