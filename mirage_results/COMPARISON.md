# Mirage vs. pretrained baselines

All models run on the same machine, CPU only (Windows, 8 threads), scored by the same code (`benchmark/common.py`). P / R are taken at each class's best-F1 confidence threshold, and *found / missed / wrong* are box counts at that same threshold (IoU ≥ 0.5). N/A = Mirage cannot produce that class (negative or attribute classes such as `No-Shoes`).

## Summary

| Use case | Existing model | Metric | Existing model | Mirage | Existing latency | Mirage latency | Better |
|---|---|---|---|---|---|---|---|
| Object detection | YOLO (best.onnx) | mAP50 (classes Mirage can name) | **0.874** | 0.068 | 810 ms | 1326 ms | YOLO |
| PPE detection | YOLO (best.onnx) | mAP50 (classes Mirage can name) | **0.781** | 0.200 | 615 ms | 1391 ms | YOLO |
| Mobile phone detection | YOLO (best.pt) | mAP50 (classes Mirage can name) | **0.560** | 0.058 | 585 ms | 3624 ms | YOLO |
| Gate open / closed | YOLO (best.onnx) | accuracy | **0.997** | 0.477 | – | 1109 ms | YOLO |
| Fire & smoke (classification) | YOLOv11-cls | mean F1 (fire + smoke) | 0.422 | **0.620** | 51 ms | 1151 ms | Mirage on smoke, YOLOv11-cls on fire |
| ANPR (plate reading) | fast-plate-ocr | exact plates (of 65) | **23** | 10 | 39 ms | 11.5 s | fast-plate-ocr |
| ANPR (deployed pipeline, detector crops) | YOLO11m plate detector + PaddleOCR | exact plates (of 65), same crops | **56** | 11 | 1.4 s | 2.2 s | PaddleOCR |

Mirage is ahead only on recognising smoke. On every localisation task (boxes) and on plate reading it is far behind the existing models, and it is slower on this CPU in every case. Latency is the median per image (per plate for ANPR) on CPU; Mirage's timing in the fast-plate-ocr ANPR row comes from the Colab run, in the deployed-pipeline row from this PC.

## Object detection (best.onnx, YOLOv10m per its metadata)

| Class | GT boxes | YOLO found / missed / wrong | Mirage found / missed / wrong | YOLO AP50 | Mirage AP50 | YOLO AP50-95 | Mirage AP50-95 | YOLO P / R | Mirage P / R |
|---|---|---|---|---|---|---|---|---|---|
| person | 454 | 451 / 3 / 9 | 162 / 292 / 166 | 0.997 | 0.272 | 0.916 | 0.108 | 0.980 / 0.993 | 0.494 / 0.357 |
| motorbike | 2 | 2 / 0 / 2 | 0 / 2 / 1 | 0.500 | 0.000 | 0.450 | 0.000 | 0.500 / 1.000 | 0.000 / 0.000 |
| gate open | 143 | 143 / 0 / 0 | 0 / 143 / 1 | 1.000 | 0.000 | 0.995 | 0.000 | 1.000 / 1.000 | 0.000 / 0.000 |
| gate closed | 157 | 157 / 0 / 0 | 0 / 157 / 1 | 1.000 | 0.000 | 1.000 | 0.000 | 1.000 / 1.000 | 0.000 / 0.000 |

| Mean over | Model | mAP50 | mAP50-95 | P | R | F1 | CPU latency (median ms/img) |
|---|---|---|---|---|---|---|---|
| all GT classes | YOLO (your trained weights) | 0.874 | 0.840 | 0.870 | 0.998 | 0.913 | 810 |
| Mirage-comparable classes | YOLO (your trained weights) | 0.874 | 0.840 | 0.870 | 0.998 | 0.913 | 810 |
| Mirage-comparable classes | Mirage | 0.068 | 0.027 | 0.123 | 0.089 | 0.104 | 1326 |

Mirage object names that did not map to any class (most frequent): text (316), text overlay (208), building (98), wall (95), sign (92), window (76), floor (67), tiled floor (65), watermark (62), screen (37), logo (35), shoe (35), metal sheet (31), tiled wall (23), pavement (20)

## PPE detection (best.onnx, YOLOv10m per its metadata)

| Class | GT boxes | YOLO found / missed / wrong | Mirage found / missed / wrong | YOLO AP50 | Mirage AP50 | YOLO AP50-95 | Mirage AP50-95 | YOLO P / R | Mirage P / R |
|---|---|---|---|---|---|---|---|---|---|
| Person | 66 | 65 / 1 / 2 | 33 / 33 / 12 | 0.998 | 0.469 | 0.741 | 0.168 | 0.970 / 0.985 | 0.733 / 0.500 |
| Helmet | 60 | 59 / 1 / 3 | 15 / 45 / 2 | 0.987 | 0.240 | 0.444 | 0.126 | 0.952 / 0.983 | 0.882 / 0.250 |
| Shoes | 80 | 74 / 6 / 0 | 0 / 80 / 1 | 0.951 | 0.000 | 0.605 | 0.000 | 1.000 / 0.925 | 0.000 / 0.000 |
| No-Shoes | 10 | 10 / 0 / 0 | N/A | 1.000 | N/A | 0.528 | N/A | 1.000 / 1.000 | N/A / N/A |
| Goggles | 1 | 0 / 1 / 1 | 1 / 0 / 3 | 0.000 | 0.250 | 0.000 | 0.100 | 0.000 / 0.000 | 0.250 / 1.000 |
| No-Goggles | 2 | 2 / 0 / 1 | N/A | 0.835 | N/A | 0.250 | N/A | 0.667 / 1.000 | N/A / N/A |
| Harness | 64 | 62 / 2 / 7 | 3 / 61 / 8 | 0.969 | 0.042 | 0.496 | 0.024 | 0.899 / 0.969 | 0.273 / 0.047 |

| Mean over | Model | mAP50 | mAP50-95 | P | R | F1 | CPU latency (median ms/img) |
|---|---|---|---|---|---|---|---|
| all GT classes | YOLO (your trained weights) | 0.820 | 0.438 | 0.784 | 0.837 | 0.805 | 615 |
| Mirage-comparable classes | YOLO (your trained weights) | 0.781 | 0.457 | 0.764 | 0.772 | 0.768 | 615 |
| Mirage-comparable classes | Mirage | 0.200 | 0.083 | 0.428 | 0.359 | 0.293 | 1391 |

Mirage object names that did not map to any class (most frequent): shelving unit (45), shipping container (21), boxes (9), gray shelving unit (9), gloves (8), bridge (5), watermark (4), sky (4), shovel (4), door (3), backpack (3), shelf (3), railing (2), shoe store shelving (2), goods (2)

## Mobile phone detection (phone_detect_v2 best.pt, YOLO11s @ 960 px; og_data test split: 100 images)

| Class | GT boxes | YOLO found / missed / wrong | Mirage found / missed / wrong | YOLO AP50 | Mirage AP50 | YOLO AP50-95 | Mirage AP50-95 | YOLO P / R | Mirage P / R |
|---|---|---|---|---|---|---|---|---|---|
| phone | 113 | 61 / 52 / 17 | 17 / 96 / 34 | 0.560 | 0.058 | 0.385 | 0.018 | 0.782 / 0.540 | 0.333 / 0.150 |

| Mean over | Model | mAP50 | mAP50-95 | P | R | F1 | CPU latency (median ms/img) |
|---|---|---|---|---|---|---|---|
| all GT classes | YOLO (your trained weights) | 0.560 | 0.385 | 0.782 | 0.540 | 0.639 | 585 |
| Mirage-comparable classes | YOLO (your trained weights) | 0.560 | 0.385 | 0.782 | 0.540 | 0.639 | 585 |
| Mirage-comparable classes | Mirage | 0.058 | 0.018 | 0.333 | 0.150 | 0.207 | 3624 |

Mirage object names that did not map to any class (most frequent): man (83), car (52), person (36), woman (33), logo (26), tree (21), hand (19), building (17), crowd (13), window (13), chair (13), text overlay (11), sign (11), text (11), wall (11)

## Mobile phones with SAHI (Slicing Aided Hyper Inference)

SAHI cuts each frame into overlapping tiles (overlap 0.2), runs the detector on every tile — and, unless noted, once on the whole frame so big phones aren't cut in half — then merges the boxes (GREEDYNMM, IOS ≥ 0.5). Small phones are seen at a larger scale, at the cost of one detector pass per tile. Same 100 test images and scoring as above. *Recall by size* uses each phone's longest side after the frame is resized to the model's 960 px input, at the run's best-F1 threshold.

| Run | mAP50 | mAP50-95 | P | R | found / missed / wrong (of 113) | Tiny (<24 px) | Small (24–64 px) | Medium/large (>64 px) | Regions per image | Median latency |
|---|---|---|---|---|---|---|---|---|---|---|
| YOLO, whole frame (plain Ultralytics, conf 0.001) | 0.560 | 0.385 | 0.782 | 0.540 | 61 / 52 / 17 | 1/2 | 14/27 | 46/84 | 1 | 585 ms |
| YOLO, whole frame (through SAHI, conf 0.01) | 0.579 | 0.392 | 0.833 | 0.531 | 60 / 53 / 12 | 1/2 | 13/27 | 46/84 | 1 | 315 ms |
| YOLO + SAHI, 640 px tiles + whole-frame pass | 0.518 | 0.358 | 0.800 | 0.460 | 52 / 61 / 13 | 0/2 | 11/27 | 41/84 | 9 | 3.2 s |
| YOLO + SAHI, 640 px tiles only | 0.208 | 0.119 | 0.326 | 0.265 | 30 / 83 / 62 | 0/2 | 6/27 | 24/84 | 8 | 2.9 s |
| YOLO + SAHI, 480 px tiles + whole-frame pass | 0.519 | 0.355 | 0.779 | 0.469 | 53 / 60 / 15 | 0/2 | 11/27 | 42/84 | 14 | 5.6 s |
| Mirage, whole frame | 0.058 | 0.018 | 0.333 | 0.150 | 17 / 96 / 34 | 0/2 | 0/27 | 17/84 | 1 | 3.6 s |
| Mirage + SAHI, 640 px tiles + whole-frame pass | 0.062 | 0.022 | 0.216 | 0.239 | 27 / 86 / 98 | 0/2 | 9/27 | 18/84 | 9 | 14.9 s |

Notes: the phone test set leaks into training (see `splits/phone/leakage_report.md`), so absolute numbers are optimistic for every run; the comparison between runs still holds. Latency is per image on this PC's CPU and grows with the number of tiles (large 4000 px frames need ~40).

## Gate open / closed as an image-level question

Mirage does not localise the gates as objects (box AP = 0), so this asks each model whether the gate is open or closed on the 300 test frames that show one gate state (GT: 143 open, 157 closed). YOLO = class of its top-scoring gate box; Mirage = `extract(form={gate: enum[open, closed]})` on the whole frame.

| Model | Accuracy | Open F1 | Closed F1 | Macro F1 |
|---|---|---|---|---|
| YOLO (best.onnx) | 0.997 | 0.997 | 0.997 | 0.997 |
| Mirage | 0.477 | 0.646 | 0.000 | 0.323 |

## Mirage configuration ablation (Mirage-comparable classes; first 60 images for ppe / object_detection, all 100 for mobile)

`keywords` = class names passed as Mirage's vocabulary bias. The best row per task was used for the full runs above.

| Task | Config | mAP50 | mAP50-95 | P | R |
|---|---|---|---|---|---|
| ppe | keywords + conf 0.05 | 0.107 | 0.044 | 0.517 | 0.115 |
| ppe | no keywords + conf 0.05 | 0.098 | 0.041 | 0.577 | 0.096 |
| ppe | keywords + default conf | 0.200 | 0.083 | 0.428 | 0.359 |
| ppe | no keywords + default conf | 0.127 | 0.048 | 0.353 | 0.132 |
| object_detection | keywords + conf 0.05 | 0.104 | 0.038 | 0.239 | 0.141 |
| object_detection | no keywords + conf 0.05 | 0.127 | 0.051 | 0.385 | 0.128 |
| object_detection | keywords + default conf | 0.063 | 0.024 | 0.188 | 0.154 |
| object_detection | no keywords + default conf | 0.163 | 0.058 | 0.354 | 0.218 |
| mobile | keywords + conf 0.05 | 0.057 | 0.034 | 0.187 | 0.150 |
| mobile | no keywords + conf 0.05 | 0.037 | 0.010 | 0.350 | 0.062 |
| mobile | keywords + default conf | 0.058 | 0.018 | 0.333 | 0.150 |
| mobile | no keywords + default conf | 0.036 | 0.014 | 0.324 | 0.097 |

## Fire & smoke (whole-image classification, 150 images: 123 fire, 27 smoke)

| Model | Accuracy | Mean P | Mean R | Mean F1 | Fire F1 | Smoke F1 | Hazard recall | Predicted fire/smoke/normal | CPU latency (median ms/img) |
|---|---|---|---|---|---|---|---|---|---|
| yolov11_cls | 0.727 | 0.404 | 0.443 | 0.422 | 0.845 | 0.000 | 0.900 | 135/0/15 | 51 |
| siglip2_classifier | 0.580 | 0.431 | 0.354 | 0.388 | 0.777 | 0.000 | 0.700 | 101/4/45 | 262 |
| mirage | 0.593 | 0.686 | 0.723 | 0.620 | 0.677 | 0.562 | 0.853 | 66/62/22 | 1151 |

**How many fire / smoke images each model caught** (image level). *Exact* = right class; *as hazard* = predicted fire or smoke (an alarm would still trigger); *missed* = predicted normal.

| Model | Fire images | Fire caught (exact) | Fire caught (as hazard) | Fire missed | Smoke images | Smoke caught (exact) | Smoke caught (as hazard) | Smoke missed |
|---|---|---|---|---|---|---|---|---|
| yolov11_cls | 123 | 109 | 109 | 14 | 27 | 0 | 26 | 1 |
| siglip2_classifier | 123 | 87 | 91 | 32 | 27 | 0 | 14 | 13 |
| mirage | 123 | 64 | 101 | 22 | 27 | 25 | 27 | 0 |

Mirage as a fire/smoke **box detector** (vs. the COCO boxes; the classifiers cannot do this). Counts are at the best-F1 confidence threshold, IoU >= 0.5:

| Class | GT boxes | Detected | Missed | False positives | AP50 | AP50-95 | P | R |
|---|---|---|---|---|---|---|---|---|
| fire | 144 | 41 | 103 | 82 | 0.151 | 0.049 | 0.333 | 0.285 |
| smoke | 52 | 6 | 46 | 36 | 0.018 | 0.005 | 0.143 | 0.115 |
| **mean** | | | | | 0.085 | 0.027 | 0.238 | 0.200 |

## ANPR — plate reading (65 annotated plate crops)

All models read the same crops (built exactly as in `ANPR Benchmarking/Untitled1.ipynb`). `_plate_fixed` = Indian plate-format character correction (O↔0, I↔1, ...; never uses the ground truth). For Mirage, `mirage_plate_fixed` also joins all of Mirage's text pieces in reading order before the correction (the notebook dropped pieces without digits). Details: `mirage_results/anpr/`.

| Model | Exact (of 65) | Within 1 char | CER | Char accuracy | Empty outputs | Valid plate format | Median latency |
|---|---|---|---|---|---|---|---|
| mirage_raw | 5 | 12 | 0.683 | 0.317 | 27 | 11 | 11.5 s |
| mirage_plate_fixed | 10 | 16 | 0.618 | 0.382 | 12 | 18 | 11.5 s |
| easyocr | 14 | 21 | 0.293 | 0.707 | 1 | 16 | 1.2 s |
| easyocr_plate_fixed | 22 | 35 | 0.241 | 0.759 | 1 | 48 | 1.2 s |
| fast_plate_ocr | 19 | 38 | 0.196 | 0.804 | 0 | 45 | 39 ms |
| fast_plate_ocr_plate_fixed | 23 | 33 | 0.199 | 0.801 | 0 | 52 | 39 ms |

Mirage latency is from the Colab run; fast-plate-ocr and EasyOCR were timed on this PC's CPU.

## ANPR — deployed pipeline vs. Mirage on the detector's plate crops

The deployed pipeline (`india_paddle_lib_cpu/app/anpr.py`, run unchanged: YOLO11m plate detector at 640 px, conf 0.25, then PaddleOCR 3.x on `frame[y1:y2, x1:x2]`) was re-run on this PC. Mirage, fast-plate-ocr and EasyOCR were given **exactly the same detector crop** PaddleOCR reads (no padding, no resizing; never the full frame). Scored on the 65 verified plates; every miss is split into *detector missed* (no box with IoU ≥ 0.5) vs *OCR misread*.

| Setup | Exact (of 65) | Within 1 char | Detector missed | OCR misread | Empty reads | CER | Median latency |
|---|---|---|---|---|---|---|---|
| Deployed pipeline end-to-end (YOLO11m detector + PaddleOCR), plate-fixed | 48 | 50 | 3 | 14 | 1 | 0.152 | 1.6 s / image |
| Deployed pipeline end-to-end, raw text | 39 | 44 | 3 | 23 | 1 | 0.231 | 1.6 s / image |
| PaddleOCR on the detector crop, plate-fixed | 56 | 58 | 0 | 9 | 1 | 0.077 | 1.4 s / crop |
| PaddleOCR on the detector crop, raw text | 45 | 50 | 0 | 20 | 1 | 0.166 | 1.4 s / crop |
| fast-plate-ocr on the same detector crop, plate-fixed | 24 | 33 | 0 | 41 | 0 | 0.202 | 28 ms / crop |
| fast-plate-ocr on the same detector crop, raw text | 21 | 37 | 0 | 44 | 0 | 0.202 | 28 ms / crop |
| EasyOCR on the same detector crop, plate-fixed | 17 | 32 | 0 | 48 | 2 | 0.276 | 549 ms / crop |
| EasyOCR on the same detector crop, raw text | 12 | 25 | 0 | 53 | 2 | 0.323 | 549 ms / crop |
| Mirage on the same detector crop, plate-fixed | 11 | 12 | 0 | 54 | 12 | 0.674 | 2.2 s / crop |
| Mirage on the same detector crop, raw text | 7 | 10 | 0 | 58 | 12 | 0.716 | 2.2 s / crop |

- **Mirage reads 11/65 plates on the same crops where PaddleOCR reads 56/65**, and it is slower per crop.
- Ranking on identical crops (plate-fixed, exact of 65): PaddleOCR 56 > fast-plate-ocr 24 > EasyOCR 17 > Mirage 11. fast-plate-ocr is by far the fastest but reads under half as many plates as PaddleOCR.
- The plate-format fix lifts PaddleOCR from 45 to 56 exact; the deployed code only does `strip()`.
- `lang="japan"` (deployed) and `lang="en"` load the same PP-OCRv6 models in PaddleOCR 3.8 and give identical results.
- The 3 *detector missed* plates in the end-to-end run are an artefact of this test: only annotated copies of the frames exist, and painting out the drawn boxes lowers the detector's score below 0.25 (the original deployed run found all 65, scores 0.54–0.65 for these 3).
- Caveats: the 65 plate boxes were annotated from this detector's own output, so detector recall is optimistic; PaddleOCR 3.8.0 / PaddlePaddle 3.2.2 here may differ from the deployed versions.
- Timing: Intel Core i5-1135G7, 4C/8T, 7.8 GB RAM, Windows 11, CPU only.

