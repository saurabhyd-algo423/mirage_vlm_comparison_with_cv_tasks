"""Split manifests + near-duplicate / leakage check (tasks 1.1 / 1.2).

  python benchmark/split_manifest.py phone      # manifest of current split, leakage report, proposed video-level split
  python benchmark/split_manifest.py tests      # test-set manifests for every other task

Phone dataset (mob_detection_data/og_data, currently split randomly per frame):
  * manifest_current.csv   one row per image: split, source video, frame no., sha256, perceptual hash, boxes, box size
  * leakage_report.md      exact duplicates, near-duplicates and same-video neighbours across train/val/test
  * proposed split         groups = source video, merged with any other image it near-duplicates (so re-exports
                           of the same footage can't straddle splits); whole groups assigned to train/val/test
                           (~70/15/15 by box count); then re-checked: zero near-duplicates across splits.
                           Written as train.txt / val.txt / test.txt + data_video_split.yaml (no images copied).
Outputs: splits/phone/ (file names only: public YouTube titles and hp_/mp_/lp_ ids).
Other tasks: splits/<task>/test_manifest.csv (kept private: names can carry people / site info).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent.parent
PHONE = ROOT.parent / "mob_detection_data" / "og_data"
OUT = ROOT / "splits"
SPLITS = ("train", "val", "test")
NEAR_DUP = 6        # dHash Hamming distance (of 64 bits) at or below which two frames count as near-duplicates
GROUP_LINK = 10     # looser distance used when GROUPING, so similar shots of one scene stay in one split
# hp_/mp_/lp_ are collections of unrelated stills (different scenes and image sizes; consecutive ids are no
# more alike than random pairs), so each still is its own group unless it near-duplicates another image.
COLLECTIONS = {"hp", "mp", "lp"}
TARGET = {"train": 0.70, "val": 0.15, "test": 0.15}


# --------------------------------------------------------------------------- helpers
def sha256(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def dhash(p, size=8):
    with Image.open(p) as im:
        g = ImageOps.exif_transpose(im).convert("L").resize((size + 1, size), Image.Resampling.LANCZOS)
    a = np.asarray(g, dtype=np.int16)
    bits = (a[:, 1:] > a[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def hamming(a, b):
    return bin(a ^ b).count("1")


def yolo_boxes(label_path, w, h):
    out = []
    if label_path.exists():
        for line in label_path.read_text().splitlines():
            p = line.split()
            if len(p) >= 5:
                out.append((int(p[0]), float(p[3]) * w, float(p[4]) * h))
    return out


def parse_phone_name(name):
    """-> (source video id, frame number or None). 'cleaned_videos_' re-exports map to the same video id."""
    stem = Path(name).stem
    m = re.match(r"^(hp|mp|lp)_(\d+)", stem)
    if m:
        return m.group(1), int(m.group(2))
    m = re.match(r"^(.*?)[_-]?f?(\d+)$", stem)
    src, frame = (m.group(1), int(m.group(2))) if m else (stem, None)
    src = src.replace("video_dataset_cleaned_videos_", "video_dataset_")
    return src or "other", frame


class UnionFind:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, i):
        while self.p[i] != i:
            self.p[i] = self.p[self.p[i]]
            i = self.p[i]
        return i

    def union(self, a, b):
        self.p[self.find(a)] = self.find(b)


def near_dup_pairs(hashes, thr=NEAR_DUP):
    """All index pairs with Hamming distance <= thr (vectorised, n ~ 1-2k)."""
    h = np.array(hashes, dtype=np.uint64)
    pairs = []
    for i in range(len(h)):
        x = np.bitwise_xor(h[i + 1:], h[i])
        d = np.array([bin(int(v)).count("1") for v in x]) if len(x) else np.array([])
        for j in np.nonzero(d <= thr)[0]:
            pairs.append((i, i + 1 + int(j), int(d[j])))
    return pairs


def write_csv(path, rows, cols=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = cols or list(rows[0])
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


# --------------------------------------------------------------------------- phone
def phone_manifest():
    rows = []
    for split in SPLITS:
        for p in sorted((PHONE / split / "images").iterdir()):
            if p.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            with Image.open(p) as im:
                w, h = ImageOps.exif_transpose(im).size
            boxes = yolo_boxes(PHONE / split / "labels" / (p.stem + ".txt"), w, h)
            src, frame = parse_phone_name(p.name)
            sizes = [max(bw, bh) for _, bw, bh in boxes]
            rows.append({"file": p.name, "split": split, "source": src, "frame": frame, "width": w, "height": h,
                         "n_boxes": len(boxes), "hard_negative": int(not boxes),
                         "median_box_px": round(float(np.median(sizes)), 1) if sizes else "",
                         "sha256": sha256(p), "dhash": f"{dhash(p):016x}", "path": str(p)})
    return rows


def leakage(rows, split_key):
    """Cross-split exact duplicates, near-duplicates and same-source frame neighbours."""
    hashes = [int(r["dhash"], 16) for r in rows]
    pairs = near_dup_pairs(hashes)
    cross = [(i, j, d) for i, j, d in pairs if rows[i][split_key] != rows[j][split_key]]
    exact = Counter()
    by_sha = defaultdict(list)
    for i, r in enumerate(rows):
        by_sha[r["sha256"]].append(i)
    for idx in by_sha.values():
        if len({rows[i][split_key] for i in idx}) > 1:
            exact["cross_split_exact_duplicate_groups"] += 1
        if len(idx) > 1:
            exact["exact_duplicate_groups_any_split"] += 1
    # per test image: has a near-duplicate in train/val? nearest same-source frame gap in train/val?
    test = [i for i, r in enumerate(rows) if r[split_key] == "test"]
    nd_partner = defaultdict(set)
    for i, j, _ in cross:
        nd_partner[i].add(rows[j][split_key])
        nd_partner[j].add(rows[i][split_key])
    frames = defaultdict(list)
    for r in rows:
        if r[split_key] != "test" and r["frame"] not in ("", None) and r["source"] not in COLLECTIONS:
            frames[r["source"]].append(int(r["frame"]))
    gaps = []
    for i in test:
        r = rows[i]
        fs = frames.get(r["source"], [])
        gaps.append(min(abs(int(r["frame"]) - f) for f in fs) if fs and r["frame"] not in ("", None) else None)
    known = [g for g in gaps if g is not None]
    src_split = defaultdict(set)
    for r in rows:
        src_split[r["source"]].add(r[split_key])
    return {
        "n_images": len(rows),
        "n_test": len(test),
        **exact,
        "cross_split_near_duplicate_pairs": len(cross),
        "test_images_with_near_duplicate_in_train_or_val": sum(1 for i in test if nd_partner[i] - {"test"}),
        "test_images_with_same_video_frame_within_1": sum(1 for g in known if g <= 1),
        "test_images_with_same_video_frame_within_25": sum(1 for g in known if g <= 25),
        "videos_in_more_than_one_split": sorted(s for s, v in src_split.items() if len(v) > 1 and s not in COLLECTIONS),
        "sources_only_in_test": sorted(s for s, v in src_split.items() if v == {"test"}),
    }, pairs


def propose_split(rows, pairs, seed=42):
    """Group by source video (collections: per still), merge anything linked by a near-duplicate,
    assign whole groups to splits."""
    uf = UnionFind(len(rows))
    first = {}
    for i, r in enumerate(rows):
        if r["source"] in COLLECTIONS:
            continue
        first.setdefault(r["source"], i)
        uf.union(i, first[r["source"]])
    for i, j, d in near_dup_pairs([int(r["dhash"], 16) for r in rows], GROUP_LINK):
        uf.union(i, j)
    groups = defaultdict(list)
    for i in range(len(rows)):
        groups[uf.find(i)].append(i)
    gl = sorted(groups.values(), key=lambda g: -sum(rows[i]["n_boxes"] for i in g))
    total = sum(r["n_boxes"] for r in rows)
    # Biggest groups first into train; then fill test and val to their targets with the remaining groups,
    # trying many shuffles and keeping the one closest to 70/15/15 that has >= 2 sources in val and test.
    rng = random.Random(seed)
    src_total = Counter()
    for r in rows:
        src_total[r["source"]] += r["n_boxes"]
    best = None
    for _ in range(3000):
        order = gl[:]
        rng.shuffle(order)
        load = {s: 0 for s in SPLITS}
        src_load = defaultdict(Counter)
        assign = {}
        for g in order:
            boxes = sum(rows[i]["n_boxes"] for i in g)
            src = rows[g[0]]["source"]
            if src in COLLECTIONS:  # spread each collection ~70/15/15 on its own
                s = min(SPLITS, key=lambda s: (src_load[src][s] + boxes) / src_total[src] - TARGET[s])
            else:                   # whole videos: fill whichever split is furthest below target
                s = min(SPLITS, key=lambda s: (load[s] + boxes) / total - TARGET[s])
            assign[id(g)] = s
            load[s] += boxes
            src_load[src][s] += boxes
        vids = {s: {rows[g[0]]["source"] for g in gl
                    if assign[id(g)] == s and rows[g[0]]["source"] not in COLLECTIONS} for s in SPLITS}
        if min(len(vids["val"]), len(vids["test"])) < 1:  # every split gets at least one whole video
            continue
        err = sum(abs(load[s] / total - TARGET[s]) for s in SPLITS)
        if best is None or err < best[0]:
            best = (err, {i: assign[id(g)] for g in gl for i in g})
    if best is None:
        raise SystemExit("could not find a split with >= 2 sources in val and test")
    for i, r in enumerate(rows):
        r["proposed_split"] = best[1][i]
        r["group"] = uf.find(i)
    return len(groups)


def run_phone():
    out = OUT / "phone"
    print("hashing", PHONE)
    rows = phone_manifest()
    cur, pairs = leakage(rows, "split")
    n_groups = propose_split(rows, pairs)
    new, _ = leakage(rows, "proposed_split")

    write_csv(out / "manifest_current.csv", rows,
              ["file", "split", "source", "frame", "width", "height", "n_boxes", "hard_negative",
               "median_box_px", "sha256", "dhash"])
    write_csv(out / "manifest_proposed.csv", rows,
              ["file", "proposed_split", "split", "source", "group", "frame", "n_boxes", "hard_negative",
               "median_box_px", "sha256", "dhash"])
    for s in SPLITS:  # image lists for YOLO (no copying); label files sit next to the images as before
        (out / f"{s}.txt").write_text("\n".join(r["path"] for r in rows if r["proposed_split"] == s) + "\n")
    (out / "data_video_split.yaml").write_text(
        "# Phone dataset, video-level split from benchmark/split_manifest.py (no images copied).\n"
        "# Paths in the .txt files are absolute on this PC; regenerate the lists on another machine.\n"
        f"path: {out.as_posix()}\ntrain: train.txt\nval: val.txt\ntest: test.txt\n\nnc: 1\nnames:\n  0: phone\n")

    def table(key):
        t = defaultdict(lambda: {s: [0, 0] for s in SPLITS})
        for r in rows:
            t[r["source"]][r[key]][0] += 1
            t[r["source"]][r[key]][1] += r["n_boxes"]
        lines = ["| Source | train (img / boxes) | val | test |", "|---|---|---|---|"]
        for src in sorted(t, key=lambda s: -sum(v[0] for v in t[s].values())):
            lines.append(f"| `{src}` | " + " | ".join(f"{t[src][s][0]} / {t[src][s][1]}" if t[src][s][0] else "–"
                                                       for s in SPLITS) + " |")
        tot = {s: (sum(1 for r in rows if r[key] == s), sum(r["n_boxes"] for r in rows if r[key] == s)) for s in SPLITS}
        lines.append("| **total** | " + " | ".join(f"**{tot[s][0]} / {tot[s][1]}**" for s in SPLITS) + " |")
        return lines

    def facts(d):
        return [f"- Exact duplicate files in more than one split: **{d.get('cross_split_exact_duplicate_groups', 0)}**",
                f"- Near-duplicate pairs across splits (dHash distance ≤ {NEAR_DUP}): **{d['cross_split_near_duplicate_pairs']}**",
                f"- Test images with a near-duplicate in train/val: **{d['test_images_with_near_duplicate_in_train_or_val']} of {d['n_test']}**",
                f"- Test images with a frame of the same video ≤ 1 frame away in train/val: **{d['test_images_with_same_video_frame_within_1']}**; ≤ 25 frames: **{d['test_images_with_same_video_frame_within_25']}**",
                f"- Videos that appear in more than one split: **{len(d['videos_in_more_than_one_split'])}** (hp_/mp_/lp_ stills are spread on purpose)"]

    hn = sum(r["hard_negative"] for r in rows)
    dom = []
    for s in ("val", "test"):
        by = Counter()
        for r in rows:
            if r["proposed_split"] == s:
                by[r["source"]] += r["n_boxes"]
        src, n = by.most_common(1)[0]
        dom.append(f"{s}: {round(100 * n / sum(by.values()))}% of boxes from `{src}`")
    md = ["# Phone dataset — split manifest and leakage check", "",
          f"Generated by `benchmark/split_manifest.py phone` from `mob_detection_data/og_data` "
          f"({len(rows)} images). Near-duplicate = perceptual hash (dHash, 64 bit) distance ≤ {NEAR_DUP}.", "",
          "## Current split (random per frame, seed 42)", ""] + facts(cur) + [
          f"- Hard negatives (images with no phone): **{hn}** in the whole dataset.", ""] + table("split") + [
          "", "## Proposed split (by video, near-duplicates kept together)", "",
          f"Images are grouped by source video, then any two images that near-duplicate each other are put in "
          f"the same group (this joins re-exported copies such as `cleaned_videos_*`). The {n_groups} groups are "
          "assigned whole to train / val / test, aiming at 70 / 15 / 15 of the phone boxes.", ""] + facts(new) + [
          ""] + table("proposed_split") + [
          "", "## Caveats", "",
          "- Only a handful of source videos exist, so a video-level split is coarse: each of val and test holds "
          "just a few videos, and per-split scores will move a lot with which videos land where "
          f"({'; '.join(dom)}). More source videos, or client-site / office footage per camera, are needed for a "
          "balanced split; long compilation videos could also be cut into scenes and grouped per scene.",
          "- `hp_` / `mp_` / `lp_` names are treated as collection ids, not frame numbers.",
          "- `hp_` / `mp_` / `lp_` are collections of unrelated stills (different scenes and sizes), so each still is its "
          "own group unless it is within dHash distance {GROUP_LINK} of another image; each collection is spread ~70/15/15. Similar-looking stills from the same web series could still sit in different splits.".format(GROUP_LINK=GROUP_LINK),
          f"- There are {hn} hard negatives. Add phone-free frames (people walking, hands near the face, "
          "other handheld objects) to every split before using this for threshold tuning.",
          "- `phone_detect_v2` was trained on the old random split, so its scores on the proposed val/test are "
          "still leaky; retrain on `data_video_split.yaml` first.", ""]
    (out / "leakage_report.md").write_text("\n".join(md), encoding="utf-8")
    (out / "summary.json").write_text(json.dumps({"current_split": cur, "proposed_split": new,
                                                  "n_groups": n_groups, "hard_negatives": hn,
                                                  "near_dup_threshold": NEAR_DUP}, indent=2))
    print("\n".join(md))


# --------------------------------------------------------------------------- other test sets
def run_tests():
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from common import TASKS
    sets = {k: (v["images"], v["labels"]) for k, v in TASKS.items() if k != "mobile"}
    sets["fire_smoke"] = (ROOT / "fire&smoke/input/images", None)
    sets["anpr"] = (ROOT / "ANPR Benchmarking/100 anotated image", None)
    summary = {}
    for task, (img_dir, lab_dir) in sets.items():
        rows = []
        for p in sorted(img_dir.iterdir()):
            if p.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            with Image.open(p) as im:
                w, h = ImageOps.exif_transpose(im).size
            boxes = yolo_boxes(lab_dir / (p.stem + ".txt"), w, h) if lab_dir else []
            rows.append({"file": p.name, "width": w, "height": h, "n_boxes": len(boxes) if lab_dir else "",
                         "classes": " ".join(f"{c}:{n}" for c, n in sorted(Counter(b[0] for b in boxes).items())),
                         "sha256": sha256(p), "dhash": f"{dhash(p):016x}"})
        pairs = near_dup_pairs([int(r["dhash"], 16) for r in rows])
        uf = UnionFind(len(rows))
        for i, j, _ in pairs:
            uf.union(i, j)
        for i, r in enumerate(rows):
            r["near_dup_cluster"] = uf.find(i)
        clusters = len({uf.find(i) for i in range(len(rows))})
        write_csv(OUT / task / "test_manifest.csv", rows)
        exact = len(rows) - len({r["sha256"] for r in rows})
        summary[task] = {"images": len(rows), "exact_duplicate_files": exact, "near_dup_pairs": len(pairs),
                         "distinct_scenes": clusters}
        print(f"{task:17s} {len(rows):4d} images  exact dups: {exact:3d}  near-dup pairs: {len(pairs):5d}  "
              f"distinct scenes (near-dup clusters): {clusters}")
    (OUT / "test_sets_summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["phone", "tests"])
    a = ap.parse_args()
    run_phone() if a.what == "phone" else run_tests()
