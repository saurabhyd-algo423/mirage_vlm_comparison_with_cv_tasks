"""SAHI (Slicing Aided Hyper Inference) for mobile-phone detection: YOLO and Mirage, with and without slicing.

  python benchmark/run_sahi.py --model yolo   --tag yolo_sahi_640                       # slices 640, overlap 0.2, + full-image pass
  python benchmark/run_sahi.py --model yolo   --tag yolo_sahi_640_slices_only --no-full
  python benchmark/run_sahi.py --model yolo   --tag yolo_sahi_480 --slice 480
  python benchmark/run_sahi.py --model mirage --tag mirage_sahi_640
  python benchmark/run_sahi.py --size-report                                              # recall by phone size, all runs

Each image is cut into overlapping tiles; the detector runs on every tile (plus, by default, once on the whole
frame, so large phones aren't cut in half); tile boxes are shifted back to frame coordinates and merged with
SAHI's GREEDYNMM (IOS >= 0.5). Same test set, ground truth and scoring code as run_detection.py, so the
numbers are directly comparable with mirage_results/mobile/{yolo,mirage}/metrics.json.
Writes mirage_results/mobile/<tag>/{predictions.json, metrics.json}.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
from PIL import Image

from common import (MIRAGE_KEYWORDS, RESULTS, TASKS, evaluate_detections, load_gt_coco, mirage_name_to_class,
                    save_json)

TASK = "mobile"
SIZE_BINS = [("tiny (<24 px at model input)", 0, 24), ("small (24-64 px)", 24, 64), ("medium/large (>64 px)", 64, 1e9)]


def merge(preds, match_threshold=0.5):
    """SAHI's own greedy non-maximum merging, same as get_sliced_prediction uses."""
    from sahi.postprocess.combine import GreedyNMMPostprocess
    return GreedyNMMPostprocess(match_threshold=match_threshold, match_metric="IOS", class_agnostic=False)(preds)


def run_yolo(gt, slice_px, overlap, full, conf):
    from sahi import AutoDetectionModel
    from sahi.predict import get_prediction, get_sliced_prediction
    m = AutoDetectionModel.from_pretrained(model_type="ultralytics", model_path=str(TASKS[TASK]["onnx"]),
                                           confidence_threshold=conf, device="cpu",
                                           image_size=TASKS[TASK]["imgsz"])
    dets, lat, tiles = [], [], []
    for im in gt["images"]:
        img = Image.open(TASKS[TASK]["images"] / im["file_name"]).convert("RGB")
        t = time.perf_counter()
        if slice_px:
            r = get_sliced_prediction(img, m, slice_height=slice_px, slice_width=slice_px,
                                      overlap_height_ratio=overlap, overlap_width_ratio=overlap,
                                      perform_standard_pred=full, postprocess_type="GREEDYNMM",
                                      postprocess_match_metric="IOS", postprocess_match_threshold=0.5, verbose=0)
            tiles.append(len(_slices(img, slice_px, overlap)) + int(full))
        else:
            r = get_prediction(img, m)
        lat.append(time.perf_counter() - t)
        for p in r.object_prediction_list:
            x1, y1, x2, y2 = p.bbox.to_xyxy()
            dets.append({"image_id": im["id"], "category_id": 0, "score": float(p.score.value),
                         "bbox": [x1, y1, x2 - x1, y2 - y1]})
    return dets, lat, tiles


def _slices(img, slice_px, overlap):
    from sahi.slicing import get_slice_bboxes
    return get_slice_bboxes(img.height, img.width, slice_height=slice_px, slice_width=slice_px,
                            overlap_height_ratio=overlap, overlap_width_ratio=overlap)


def run_mirage(gt, slice_px, overlap, full):
    import cactus
    from sahi.prediction import ObjectPrediction
    m = cactus.Mirage()

    def describe(region):
        r = m.describe(region, sections=["objects"], fields=["bbox", "score"], max_objects=100,
                       keywords=MIRAGE_KEYWORDS[TASK])  # same config as the plain Mirage run (keywords, default conf)
        out = []
        for o in r.get("objects", []):
            if mirage_name_to_class(TASK, o["name"]) != 0:
                continue
            x1, y1, x2, y2 = o["bbox"]
            W, H = region.size
            out.append((x1 * W / 1000, y1 * H / 1000, x2 * W / 1000, y2 * H / 1000, float(o.get("score", 0.5))))
        return out

    dets, lat, tiles = [], [], []
    for im in gt["images"]:
        img = Image.open(TASKS[TASK]["images"] / im["file_name"]).convert("RGB")
        t = time.perf_counter()
        boxes = _slices(img, slice_px, overlap) if slice_px else []
        regions = ([(0, 0, img.width, img.height)] if full or not slice_px else []) + \
                  [b for b in boxes if (b[0], b[1], b[2], b[3]) != (0, 0, img.width, img.height)]
        preds = []
        for x0, y0, x1, y1 in regions:
            for bx1, by1, bx2, by2, s in describe(img.crop((x0, y0, x1, y1))):
                if bx2 - bx1 <= 0 or by2 - by1 <= 0:
                    continue
                preds.append(ObjectPrediction(bbox=[x0 + bx1, y0 + by1, x0 + bx2, y0 + by2], category_id=0,
                                              category_name="phone", score=s,
                                              full_shape=[img.height, img.width]))
        merged = merge(preds) if len(preds) > 1 else preds
        lat.append(time.perf_counter() - t)
        tiles.append(len(regions))
        for p in merged:
            x1, y1, x2, y2 = p.bbox.to_xyxy()
            dets.append({"image_id": im["id"], "category_id": 0, "score": float(p.score.value),
                         "bbox": [x1, y1, x2 - x1, y2 - y1]})
    return dets, lat, tiles


def recall_by_size(gt, dets):
    """Recall per GT size bin at the run's best-F1 threshold (IoU >= 0.5, greedy). Size = longest box side
    after the frame is resized to the model's 960 px input, i.e. how big the phone looks to the detector."""
    from common import _iou_xywh, _pr_at_best_f1
    pr = _pr_at_best_f1(gt, dets, 0)
    thr = pr["conf"] if pr and pr["conf"] is not None else 1.0
    imgs = {i["id"]: i for i in gt["images"]}
    use = sorted((d for d in dets if d["score"] >= thr), key=lambda d: -d["score"])
    gts = {}
    for a in gt["annotations"]:
        gts.setdefault(a["image_id"], []).append(a)
    hit = set()
    for d in use:
        best, bj = 0.5, None
        for a in gts.get(d["image_id"], []):
            if a["id"] in hit:
                continue
            iou = _iou_xywh(d["bbox"], a["bbox"])
            if iou >= best:
                best, bj = iou, a["id"]
        if bj is not None:
            hit.add(bj)
    out = {}
    for name, lo, hi in SIZE_BINS:
        sel = []
        for a in gt["annotations"]:
            im = imgs[a["image_id"]]
            eff = max(a["bbox"][2], a["bbox"][3]) * TASKS[TASK]["imgsz"] / max(im["width"], im["height"])
            if lo <= eff < hi:
                sel.append(a["id"])
        out[name] = {"n_gt": len(sel), "found": sum(i in hit for i in sel),
                     "recall": round(sum(i in hit for i in sel) / len(sel), 3) if sel else None}
    return {"threshold": thr, "bins": out}


def size_report():
    gt = load_gt_coco(TASK)
    rows = {}
    for d in sorted((RESULTS / TASK).iterdir()):
        p = d / "predictions.json"
        if d.name.startswith("abl_") or not p.exists():
            continue
        rows[d.name] = recall_by_size(gt, json.loads(p.read_text()))
        mj = d / "metrics.json"
        if mj.exists():
            m = json.loads(mj.read_text())
            m["recall_by_size"] = rows[d.name]
            save_json(m, mj)
    for k, v in rows.items():
        print(f"{k:28s} thr {v['threshold']:.3f}  " + "  ".join(
            f"{n.split(' ')[0]} {b['found']}/{b['n_gt']}" for n, b in v["bins"].items()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["yolo", "mirage"])
    ap.add_argument("--tag")
    ap.add_argument("--slice", type=int, default=640, help="tile size in px (0 = no slicing)")
    ap.add_argument("--overlap", type=float, default=0.2)
    ap.add_argument("--no-full", action="store_true", help="skip the extra whole-frame pass")
    ap.add_argument("--conf", type=float, default=0.01, help="YOLO score floor inside SAHI")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--size-report", action="store_true")
    a = ap.parse_args()
    if a.size_report:
        return size_report()

    gt = load_gt_coco(TASK)
    if a.limit:
        keep = {im["id"] for im in gt["images"][:a.limit]}
        gt["images"] = [im for im in gt["images"] if im["id"] in keep]
        gt["annotations"] = [x for x in gt["annotations"] if x["image_id"] in keep]
    full = not a.no_full
    if a.model == "yolo":
        dets, lat, tiles = run_yolo(gt, a.slice, a.overlap, full, a.conf)
    else:
        dets, lat, tiles = run_mirage(gt, a.slice, a.overlap, full)
    lat_ms = np.array(lat) * 1000
    out = {"task": TASK, "model": a.tag,
           "sahi": {"slice_px": a.slice, "overlap": a.overlap, "full_frame_pass": full,
                    "merge": "GREEDYNMM, IOS >= 0.5", "yolo_conf_floor": a.conf if a.model == "yolo" else None,
                    "median_regions_per_image": float(np.median(tiles)) if tiles else None},
           "timing_cpu": {"n_images": len(lat), "mean_latency_ms": float(lat_ms.mean()),
                          "median_latency_ms": float(np.median(lat_ms)), "fps": float(1000 / lat_ms.mean())},
           "all_classes": evaluate_detections(gt, dets),
           "mirage_comparable_classes": evaluate_detections(gt, dets, {0}),
           "recall_by_size": recall_by_size(gt, dets)}
    d = RESULTS / TASK / a.tag
    save_json(dets, d / "predictions.json")
    save_json(out, d / "metrics.json")
    c = out["all_classes"]["classes"]["phone"]
    print(f"[{a.tag}] mAP50={c['map50']:.3f} mAP50-95={c['map50_95']:.3f} P={c['precision']:.3f} "
          f"R={c['recall']:.3f} found {c['tp']}/{c['n_gt']} FP {c['fp']} | median {np.median(lat_ms):.0f} ms/img")
    print("   recall by size:", {k.split(' ')[0]: f"{v['found']}/{v['n_gt']}" for k, v in out["recall_by_size"]["bins"].items()})


if __name__ == "__main__":
    main()
