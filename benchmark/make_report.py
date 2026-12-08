"""Collect every metrics.json into comparison CSVs and mirage_results/COMPARISON.md."""
from __future__ import annotations

import csv
import json

from common import RESULTS, mirage_classes, TASKS


def load(*parts):
    p = RESULTS.joinpath(*parts, "metrics.json")
    return json.loads(p.read_text()) if p.exists() else None


def f(x):
    return "N/A" if x is None else f"{x:.3f}"


def detection_section(task, title):
    y, m = load(task, "yolo"), load(task, "mirage")
    if not y:
        return [], []
    comparable = set(mirage_classes(task))
    lines = [f"## {title}", ""]
    rows = []
    hdr = ("| Class | GT boxes | YOLO found / missed / wrong | Mirage found / missed / wrong | YOLO AP50 | Mirage AP50 | "
           "YOLO AP50-95 | Mirage AP50-95 | YOLO P / R | Mirage P / R |")
    lines += [hdr, "|" + "---|" * 10]
    for name, yv in y["all_classes"]["classes"].items():
        mv = m["all_classes"]["classes"].get(name) if m else None
        ok = yv["class_id"] in comparable
        mm = (lambda k: f(mv[k])) if (mv and ok) else (lambda k: "N/A")
        cnt = lambda v: f"{v['tp']} / {v['n_gt'] - v['tp']} / {v['fp']}"
        lines.append(f"| {name} | {yv['n_gt']} | {cnt(yv)} | {cnt(mv) if (mv and ok) else 'N/A'} | "
                     f"{f(yv['map50'])} | {mm('map50')} | {f(yv['map50_95'])} | "
                     f"{mm('map50_95')} | {f(yv['precision'])} / {f(yv['recall'])} | "
                     f"{mm('precision')} / {mm('recall')} |")
        for model, v, avail in (("yolo", yv, True), ("mirage", mv, ok and mv is not None)):
            # counts at the best-F1 confidence threshold (IoU >= 0.5), i.e. the same point as P / R
            counts = ([v["tp"], yv["n_gt"] - v["tp"], v["fp"],
                       round(v["conf"], 4) if v.get("conf") is not None else "N/A"]
                      if avail else ["N/A"] * 4)
            rows.append([task, model, name, yv["n_gt"]] + counts +
                        ([round(v[k], 4) for k in ("map50", "map50_95", "precision", "recall", "f1")]
                         if avail else ["N/A"] * 5))
    lines.append("")
    lines.append("| Mean over | Model | mAP50 | mAP50-95 | P | R | F1 | CPU latency (median ms/img) |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for scope, key in (("all GT classes", "all_classes"), ("Mirage-comparable classes", "mirage_comparable_classes")):
        for model, d in (("YOLO (your trained weights)", y), ("Mirage", m)):
            if not d:
                continue
            if model == "Mirage" and key == "all_classes":
                continue  # Mirage cannot emit negative/attribute classes; the fair mean is the comparable one
            mn = d[key]["mean"]
            lines.append(f"| {scope} | {model} | {f(mn['map50'])} | {f(mn['map50_95'])} | {f(mn['precision'])} | "
                         f"{f(mn['recall'])} | {f(mn['f1'])} | {d['timing_cpu']['median_latency_ms']:.0f} |")
    if m and m.get("unmapped_names_top"):
        top = ", ".join(f"{k} ({v})" for k, v in list(m["unmapped_names_top"].items())[:15])
        lines += ["", f"Mirage object names that did not map to any class (most frequent): {top}"]
    lines.append("")
    return lines, rows


def summary_section():
    """One row per use case: the existing model vs. Mirage on that task's headline metric."""
    rows = []
    for task, label in (("object_detection", "Object detection"), ("ppe", "PPE detection"),
                        ("mobile", "Mobile phone detection")):
        y, m = load(task, "yolo"), load(task, "mirage")
        if not (y and m):
            continue
        yk, mk = y["mirage_comparable_classes"]["mean"], m["mirage_comparable_classes"]["mean"]
        rows.append(f"| {label} | YOLO ({TASKS[task]['onnx'].name}) | mAP50 (classes Mirage can name) | "
                    f"**{f(yk['map50'])}** | {f(mk['map50'])} | {y['timing_cpu']['median_latency_ms']:.0f} ms | "
                    f"{m['timing_cpu']['median_latency_ms']:.0f} ms | YOLO |")
    g = load("object_detection", "gate_state")
    if g:
        rows.append(f"| Gate open / closed | YOLO (best.onnx) | accuracy | **{f(g['yolo']['accuracy'])}** | "
                    f"{f(g['mirage']['accuracy'])} | – | {g['mirage_median_latency_ms_cpu']:.0f} ms | YOLO |")
    fs = {n: load("fire_smoke", n) for n in ("yolov11_cls", "mirage")}
    if all(fs.values()):
        y, m = fs["yolov11_cls"], fs["mirage"]
        rows.append(f"| Fire & smoke (classification) | YOLOv11-cls | mean F1 (fire + smoke) | "
                    f"{f(y['classification']['mean_f1'])} | **{f(m['classification']['mean_f1'])}** | "
                    f"{y['timing_cpu']['median_latency_ms']:.0f} ms | {m['timing_cpu']['median_latency_ms']:.0f} ms | "
                    "Mirage on smoke, YOLOv11-cls on fire |")
    anpr = RESULTS / "anpr" / "anpr_summary_comparison.csv"
    if anpr.exists():
        a = {r["model"]: r for r in csv.DictReader(open(anpr, encoding="utf-8"))}
        b, mm = a.get("fast_plate_ocr_plate_fixed"), a.get("mirage_rejoined_plate_fixed") or a.get("mirage_plate_fixed")
        if b and mm:
            rows.append(f"| ANPR (plate reading) | fast-plate-ocr | exact plates (of {b['n_plates']}) | "
                        f"**{b['exact_matches']}** | {mm['exact_matches']} | {float(b['median_latency_ms']):.0f} ms | "
                        f"{float(mm['median_latency_ms']) / 1000:.1f} s | fast-plate-ocr |")
    pr = _pipeline_results()
    if pr:
        s, timing, mir = pr
        rows.append(f"| ANPR (deployed pipeline, detector crops) | YOLO11m plate detector + PaddleOCR | "
                    f"exact plates (of {s['crop_paddle_japan_fixed']['plates']}), same crops | "
                    f"**{s['crop_paddle_japan_fixed']['exact']}** | {s['mirage_fixed']['exact']} | "
                    f"{timing['paddle_ocr_median_ms_per_crop']['japan'] / 1000:.1f} s | "
                    f"{mir['mirage_fixed']['median_ms_per_crop'] / 1000:.1f} s | PaddleOCR |")
    if not rows:
        return []
    return ["## Summary", "",
            "| Use case | Existing model | Metric | Existing model | Mirage | Existing latency | Mirage latency | Better |",
            "|" + "---|" * 8] + rows + [
            "", "Mirage is ahead only on recognising smoke. On every localisation task (boxes) and on plate "
            "reading it is far behind the existing models, and it is slower on this CPU in every case. "
            "Latency is the median per image (per plate for ANPR) on CPU; Mirage's timing in the fast-plate-ocr "
            "ANPR row comes from the Colab run, in the deployed-pipeline row from this PC.", ""]


def anpr_section():
    p = RESULTS / "anpr" / "anpr_summary_comparison.csv"
    if not p.exists():
        return []
    rows = list(csv.DictReader(open(p, encoding="utf-8")))
    note = ("All models read the same crops (built exactly as in `ANPR Benchmarking/Untitled1.ipynb`). "
            "`_plate_fixed` = Indian plate-format character correction (O↔0, I↔1, ...; never uses the ground truth). ")
    if any(r["model"].startswith("mirage_rejoined") for r in rows):
        note += ("`mirage_rejoined` = all of Mirage's text pieces joined in reading order (the notebook dropped "
                 "pieces without digits). ")
    else:
        note += ("For Mirage, `mirage_plate_fixed` also joins all of Mirage's text pieces in reading order before "
                 "the correction (the notebook dropped pieces without digits). ")
    out = ["## ANPR — plate reading (65 annotated plate crops)", "",
           note + "Details: `mirage_results/anpr/`.", "",
           "| Model | Exact (of 65) | Within 1 char | CER | Char accuracy | Empty outputs | Valid plate format | "
           "Median latency |", "|" + "---|" * 8]
    for r in rows:
        lat = float(r["median_latency_ms"]) if r["median_latency_ms"] not in ("", "N/A") else None
        lat_s = "N/A" if lat is None else (f"{lat / 1000:.1f} s" if lat >= 1000 else f"{lat:.0f} ms")
        out.append(f"| {r['model']} | {r['exact_matches']} | {r['within_1_char']} | {float(r['cer']):.3f} | "
                   f"{float(r['char_accuracy']):.3f} | {r['empty_outputs']} | {r['valid_plate_format']} | {lat_s} |")
    out += ["", "Mirage latency is from the Colab run; fast-plate-ocr and EasyOCR were timed on this PC's CPU.", ""]
    return out


def _pipeline_results():
    """Plate-free summaries written by run_paddle_pipeline.py / run_anpr_pipeline.py (None if not run)."""
    pl = RESULTS / "anpr" / "pipeline" / "paddle_local" / "summary.json"
    mi = RESULTS / "anpr" / "pipeline" / "pipeline" / "summary.json"
    if not (pl.exists() and mi.exists()):
        return None
    p, m = json.loads(pl.read_text()), json.loads(mi.read_text())
    return p["models"], p["timing"], m["models"]


PIPELINE_ROWS = [  # (key in paddle_local summary, label, where timing comes from)
    ("full_pipeline_fixed", "Deployed pipeline end-to-end (YOLO11m detector + PaddleOCR), plate-fixed", "full"),
    ("full_pipeline_raw", "Deployed pipeline end-to-end, raw text", "full"),
    ("crop_paddle_japan_fixed", "PaddleOCR on the detector crop, plate-fixed", "paddle"),
    ("crop_paddle_japan_raw", "PaddleOCR on the detector crop, raw text", "paddle"),
    ("fast_plate_ocr_fixed", "fast-plate-ocr on the same detector crop, plate-fixed", "fast_plate_ocr"),
    ("fast_plate_ocr_raw", "fast-plate-ocr on the same detector crop, raw text", "fast_plate_ocr"),
    ("easyocr_fixed", "EasyOCR on the same detector crop, plate-fixed", "easyocr"),
    ("easyocr_raw", "EasyOCR on the same detector crop, raw text", "easyocr"),
    ("mirage_fixed", "Mirage on the same detector crop, plate-fixed", "mirage"),
    ("mirage_raw", "Mirage on the same detector crop, raw text", "mirage"),
]


def _ms(x):
    return f"{x / 1000:.1f} s / crop" if x >= 1000 else f"{x:.0f} ms / crop"


def anpr_pipeline_section():
    r = _pipeline_results()
    if not r:
        return [], []
    s, timing, mir = r
    lat = {"full": f"{timing['full_pipeline_median_ms_per_image_wall'] / 1000:.1f} s / image",
           "paddle": _ms(timing["paddle_ocr_median_ms_per_crop"]["japan"])}
    for name in ("mirage", "fast_plate_ocr", "easyocr"):
        if f"{name}_fixed" in mir:
            lat[name] = _ms(mir[f"{name}_fixed"]["median_ms_per_crop"])
            s = {**s, f"{name}_fixed": mir[f"{name}_fixed"], f"{name}_raw": mir[f"{name}_raw"]}
    out = ["## ANPR — deployed pipeline vs. Mirage on the detector's plate crops", "",
           "The deployed pipeline (`india_paddle_lib_cpu/app/anpr.py`, run unchanged: YOLO11m plate detector "
           "at 640 px, conf 0.25, then PaddleOCR 3.x on `frame[y1:y2, x1:x2]`) was re-run on this PC. Mirage, "
           "fast-plate-ocr and EasyOCR were given **exactly the same detector crop** PaddleOCR reads (no padding, no resizing; never the "
           "full frame). Scored on the 65 verified plates; every miss is split into *detector missed* "
           "(no box with IoU ≥ 0.5) vs *OCR misread*.", "",
           "| Setup | Exact (of 65) | Within 1 char | Detector missed | OCR misread | Empty reads | CER | Median latency |",
           "|" + "---|" * 8]
    csv_rows = []
    for key, label, t in PIPELINE_ROWS:
        if key not in s:
            continue
        v = s[key]
        out.append(f"| {label} | {v['exact']} | {v['within_1_char']} | {v['wrong_detector_missed']} | "
                   f"{v['wrong_ocr_misread']} | {v['empty_reads']} | {v['mean_cer']:.3f} | {lat[t]} |")
        csv_rows.append([key, label, v["plates"], v["exact"], v["within_1_char"], v["wrong_detector_missed"],
                         v["wrong_ocr_misread"], v["empty_reads"], v["mean_cer"], lat[t]])
    out += ["",
            f"- **Mirage reads {s['mirage_fixed']['exact']}/65 plates on the same crops where PaddleOCR reads "
            f"{s['crop_paddle_japan_fixed']['exact']}/65**, and it is slower per crop.",
            "- Ranking on identical crops (plate-fixed, exact of 65): PaddleOCR "
            f"{s['crop_paddle_japan_fixed']['exact']} > fast-plate-ocr {s.get('fast_plate_ocr_fixed', {}).get('exact', '–')} "
            f"> EasyOCR {s.get('easyocr_fixed', {}).get('exact', '–')} > Mirage {s['mirage_fixed']['exact']}. "
            "fast-plate-ocr is by far the fastest but reads under half as many plates as PaddleOCR.",
            f"- The plate-format fix lifts PaddleOCR from {s['crop_paddle_japan_raw']['exact']} to "
            f"{s['crop_paddle_japan_fixed']['exact']} exact; the deployed code only does `strip()`.",
            "- `lang=\"japan\"` (deployed) and `lang=\"en\"` load the same PP-OCRv6 models in PaddleOCR 3.8 and "
            "give identical results.",
            "- The 3 *detector missed* plates in the end-to-end run are an artefact of this test: only annotated "
            "copies of the frames exist, and painting out the drawn boxes lowers the detector's score below 0.25 "
            "(the original deployed run found all 65, scores 0.54–0.65 for these 3).",
            "- Caveats: the 65 plate boxes were annotated from this detector's own output, so detector recall is "
            "optimistic; PaddleOCR 3.8.0 / PaddlePaddle 3.2.2 here may differ from the deployed versions.",
            f"- Timing: {timing['machine']}.", ""]
    return out, csv_rows


SAHI_RUNS = [  # (folder under mirage_results/mobile, label)
    ("yolo", "YOLO, whole frame (plain Ultralytics, conf 0.001)"),
    ("yolo_sahi_noslice", "YOLO, whole frame (through SAHI, conf 0.01)"),
    ("yolo_sahi_640", "YOLO + SAHI, 640 px tiles + whole-frame pass"),
    ("yolo_sahi_640_slices_only", "YOLO + SAHI, 640 px tiles only"),
    ("yolo_sahi_480", "YOLO + SAHI, 480 px tiles + whole-frame pass"),
    ("mirage", "Mirage, whole frame"),
    ("mirage_sahi_640", "Mirage + SAHI, 640 px tiles + whole-frame pass"),
]


def sahi_section():
    runs = [(t, label, load("mobile", t)) for t, label in SAHI_RUNS]
    runs = [r for r in runs if r[2]]
    if not any(t.endswith(("640", "480", "only")) for t, _, _ in runs):
        return [], []
    bins = None
    out = ["## Mobile phones with SAHI (Slicing Aided Hyper Inference)", "",
           "SAHI cuts each frame into overlapping tiles (overlap 0.2), runs the detector on every tile — and, unless "
           "noted, once on the whole frame so big phones aren't cut in half — then merges the boxes (GREEDYNMM, "
           "IOS ≥ 0.5). Small phones are seen at a larger scale, at the cost of one detector pass per tile. Same 100 "
           "test images and scoring as above. *Recall by size* uses each phone's longest side after the frame is "
           "resized to the model's 960 px input, at the run's best-F1 threshold.", "",
           "| Run | mAP50 | mAP50-95 | P | R | found / missed / wrong (of 113) | Tiny (<24 px) | Small (24–64 px) | "
           "Medium/large (>64 px) | Regions per image | Median latency |", "|" + "---|" * 11]
    rows = []
    for t, label, m in runs:
        c = m["all_classes"]["classes"]["phone"]
        rb = m.get("recall_by_size", {}).get("bins", {})
        sz = [f"{v['found']}/{v['n_gt']}" for v in rb.values()] if rb else ["–"] * 3
        regions = m.get("sahi", {}).get("median_regions_per_image") or 1
        lat = m["timing_cpu"]["median_latency_ms"]
        lat_s = f"{lat / 1000:.1f} s" if lat >= 1000 else f"{lat:.0f} ms"
        out.append(f"| {label} | {f(c['map50'])} | {f(c['map50_95'])} | {f(c['precision'])} | {f(c['recall'])} | "
                   f"{c['tp']} / {c['n_gt'] - c['tp']} / {c['fp']} | " + " | ".join(sz) +
                   f" | {regions:.0f} | {lat_s} |")
        if t not in ("yolo", "mirage"):  # plain runs are already in detection_comparison.csv
            rows.append(["mobile", t, "phone", c["n_gt"], c["tp"], c["n_gt"] - c["tp"], c["fp"],
                         round(c["conf"], 4) if c.get("conf") is not None else "N/A"] +
                        [round(c[k], 4) for k in ("map50", "map50_95", "precision", "recall", "f1")])
    out += ["", "Notes: the phone test set leaks into training (see `splits/phone/leakage_report.md`), so absolute "
            "numbers are optimistic for every run; the comparison between runs still holds. Latency is per image "
            "on this PC's CPU and grows with the number of tiles (large 4000 px frames need ~40).", ""]
    return out, rows


def main():
    md = ["# Mirage vs. pretrained baselines", "",
          "All models run on the same machine, CPU only (Windows, 8 threads), scored by the same code "
          "(`benchmark/common.py`). P / R are taken at each class's best-F1 confidence threshold, and "
          "*found / missed / wrong* are box counts at that same threshold (IoU ≥ 0.5). "
          "N/A = Mirage cannot produce that class (negative or attribute classes such as `No-Shoes`).", ""]
    md += summary_section()
    det_rows = []
    for task, title in (("object_detection", "Object detection (best.onnx, YOLOv10m per its metadata)"),
                        ("ppe", "PPE detection (best.onnx, YOLOv10m per its metadata)"),
                        ("mobile", "Mobile phone detection (phone_detect_v2 best.pt, YOLO11s @ 960 px; "
                                   "og_data test split: 100 images)")):
        lines, rows = detection_section(task, title)
        md += lines
        det_rows += rows
    sahi_md, sahi_rows = sahi_section()
    md += sahi_md
    det_rows += sahi_rows
    g = load("object_detection", "gate_state")
    if g:
        md += ["## Gate open / closed as an image-level question",
               "", f"Mirage does not localise the gates as objects (box AP = 0), so this asks each model whether the "
               f"gate is open or closed on the {g['n_images_with_single_gate_state']} test frames that show one gate "
               f"state (GT: {g['gt_distribution']['open']} open, {g['gt_distribution']['closed']} closed). "
               "YOLO = class of its top-scoring gate box; Mirage = `extract(form={gate: enum[open, closed]})` on the whole frame.", "",
               "| Model | Accuracy | Open F1 | Closed F1 | Macro F1 |", "|---|---|---|---|---|"]
        for k, label in (("yolo", "YOLO (best.onnx)"), ("mirage", "Mirage")):
            v = g[k]
            md.append(f"| {label} | {f(v['accuracy'])} | {f(v['open']['f1'])} | {f(v['closed']['f1'])} | {f(v['macro_f1'])} |")
        md.append("")

    abl = []
    for task in ("ppe", "object_detection", "mobile"):
        for tag, desc in (("abl_kw_conf005", "keywords + conf 0.05"), ("abl_nokw_conf005", "no keywords + conf 0.05"),
                          ("abl_kw_default", "keywords + default conf"), ("abl_nokw_default", "no keywords + default conf")):
            d = load(task, tag)
            if d:
                mn = d["mirage_comparable_classes"]["mean"]
                abl.append(f"| {task} | {desc} | {f(mn['map50'])} | {f(mn['map50_95'])} | {f(mn['precision'])} | {f(mn['recall'])} |")
    if abl:
        md += ["## Mirage configuration ablation (Mirage-comparable classes; first 60 images for ppe / "
               "object_detection, all 100 for mobile)", "",
               "`keywords` = class names passed as Mirage's vocabulary bias. The best row per task was used for the full runs above.", "",
               "| Task | Config | mAP50 | mAP50-95 | P | R |", "|---|---|---|---|---|---|"] + abl + [""]

    with open(RESULTS / "detection_comparison.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["task", "model", "class", "n_gt", "n_detected", "n_missed", "n_false_positives",
                    "conf_threshold", "map50", "map50_95", "precision", "recall", "f1"])
        w.writerows(det_rows)

    md += ["## Fire & smoke (whole-image classification, 150 images: 123 fire, 27 smoke)", "",
           "| Model | Accuracy | Mean P | Mean R | Mean F1 | Fire F1 | Smoke F1 | Hazard recall | Predicted fire/smoke/normal | CPU latency (median ms/img) |",
           "|" + "---|" * 10]
    fs_rows, catch_md = [], []
    for name in ("yolov11_cls", "siglip2_classifier", "mirage"):
        d = load("fire_smoke", name)
        if not d:
            continue
        c = d["classification"]
        pd = c["pred_distribution"]
        md.append(f"| {name} | {f(c['accuracy'])} | {f(c['mean_precision'])} | {f(c['mean_recall'])} | "
                  f"{f(c['mean_f1'])} | {f(c['per_class']['fire']['f1'])} | {f(c['per_class']['smoke']['f1'])} | "
                  f"{f(c['hazard_recall'])} | {pd['fire']}/{pd['smoke']}/{pd['normal']} | "
                  f"{d['timing_cpu']['median_latency_ms']:.0f} |")
        # Image-level catch counts. "exact" = predicted the right class; "as hazard" = predicted
        # fire OR smoke (an alarm would still fire); "missed" = predicted normal.
        preds = json.loads(RESULTS.joinpath("fire_smoke", name, "predictions.json").read_text())
        cnt = {}
        for cls in ("fire", "smoke"):
            rows = [r for r in preds if r["gt"] == cls]
            cnt[cls] = {"n": len(rows), "exact": sum(r["pred"] == cls for r in rows),
                        "hazard": sum(r["pred"] in ("fire", "smoke") for r in rows),
                        "missed": sum(r["pred"] == "normal" for r in rows)}
        cf, cs = cnt["fire"], cnt["smoke"]
        catch_md.append(f"| {name} | {cf['n']} | {cf['exact']} | {cf['hazard']} | {cf['missed']} | "
                        f"{cs['n']} | {cs['exact']} | {cs['hazard']} | {cs['missed']} |")
        fs_rows.append([name, cf["n"], cf["exact"], cf["hazard"], cf["missed"],
                        cs["n"], cs["exact"], cs["hazard"], cs["missed"],
                        c["accuracy"], c["mean_precision"], c["mean_recall"], c["mean_f1"],
                        c["hazard_recall"], d["timing_cpu"]["median_latency_ms"]])
    if catch_md:
        md += ["", "**How many fire / smoke images each model caught** (image level). "
               "*Exact* = right class; *as hazard* = predicted fire or smoke (an alarm would still trigger); "
               "*missed* = predicted normal.", "",
               "| Model | Fire images | Fire caught (exact) | Fire caught (as hazard) | Fire missed | "
               "Smoke images | Smoke caught (exact) | Smoke caught (as hazard) | Smoke missed |",
               "|" + "---|" * 9] + catch_md
    d = load("fire_smoke", "mirage")
    box_rows = []
    if d and "detection" in d:
        md += ["", "Mirage as a fire/smoke **box detector** (vs. the COCO boxes; the classifiers cannot do this). "
               "Counts are at the best-F1 confidence threshold, IoU >= 0.5:", "",
               "| Class | GT boxes | Detected | Missed | False positives | AP50 | AP50-95 | P | R |",
               "|" + "---|" * 9]
        for n, v in d["detection"]["classes"].items():
            md.append(f"| {n} | {v['n_gt']} | {v['tp']} | {v['n_gt'] - v['tp']} | {v['fp']} | {f(v['map50'])} | "
                      f"{f(v['map50_95'])} | {f(v['precision'])} | {f(v['recall'])} |")
            box_rows.append(["mirage", n, v["n_gt"], v["tp"], v["n_gt"] - v["tp"], v["fp"],
                             v["map50"], v["map50_95"], v["precision"], v["recall"], v["f1"]])
        mn = d["detection"]["mean"]
        md.append(f"| **mean** | | | | | {f(mn['map50'])} | {f(mn['map50_95'])} | {f(mn['precision'])} | {f(mn['recall'])} |")
    with open(RESULTS / "fire_smoke_comparison.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "n_fire_images", "fire_caught_exact", "fire_caught_as_hazard", "fire_missed",
                    "n_smoke_images", "smoke_caught_exact", "smoke_caught_as_hazard", "smoke_missed",
                    "accuracy", "mean_precision", "mean_recall", "mean_f1", "hazard_recall", "median_latency_ms_cpu"])
        w.writerows(fs_rows)
    if box_rows:
        with open(RESULTS / "fire_smoke_box_detection.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["model", "class", "n_gt_boxes", "n_detected", "n_missed", "n_false_positives",
                        "map50", "map50_95", "precision", "recall", "f1"])
            w.writerows(box_rows)

    md += [""] + anpr_section()
    pipe_md, pipe_rows = anpr_pipeline_section()
    md += pipe_md
    if pipe_rows:  # aggregate counts only, no plate numbers
        with open(RESULTS / "anpr" / "anpr_pipeline_summary.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["setup", "description", "n_plates", "exact", "within_1_char", "detector_missed",
                        "ocr_misread", "empty_reads", "mean_cer", "median_latency"])
            w.writerows(pipe_rows)
    (RESULTS / "COMPARISON.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
