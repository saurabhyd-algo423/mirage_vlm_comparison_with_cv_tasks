"""Build ANPR comparison CSVs from the 'ANPR Benchmarking' results.

Models compared on the same 65 annotated plate crops:
  * mirage_raw          - Mirage's crop OCR exactly as it came out (crop_ocr.csv)
  * mirage_plate_fixed  - the same text after Indian plate-format correction
                          (O<->0, I<->1, B<->8 ... decided by position in the plate
                          pattern; ground truth is never used)
  * any baseline        - drop a CSV in "ANPR Benchmarking/baselines/<model>.csv"
                          with columns image_name, box_number, predicted_text
                          (optional: ms) and re-run; it gets added automatically.

  python benchmark/make_anpr_comparison.py

Writes mirage_results/anpr/:
  anpr_comparison.csv          one row per plate crop, every model side by side
  anpr_summary_comparison.csv  one row per model (exact-match rate, CER, ...)
"""
from __future__ import annotations

import csv
import json
import re
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "ANPR Benchmarking"
OUT = ROOT / "mirage_results" / "anpr"

STATES = set("AN AP AR AS BR CG CH DD DL DN GA GJ HP HR JH JK KA KL LA LD MH ML MN MP MZ NL OD OR PB PY RJ SK TN "
             "TR TS UK UP WB".split())
TO_LETTER = {"0": "O", "1": "I", "2": "Z", "4": "A", "5": "S", "6": "G", "8": "B"}
TO_DIGIT = {"O": "0", "D": "0", "Q": "0", "U": "0", "I": "1", "L": "1", "T": "1", "Z": "2", "A": "4",
            "S": "5", "G": "6", "B": "8"}


def edit_distance(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def _fit(s, kind):
    """Coerce string s to all-letters or all-digits; return (text, substitutions) or None."""
    out, subs = [], 0
    for ch in s:
        if kind == "L":
            if ch.isalpha():
                out.append(ch)
            elif ch in TO_LETTER:
                out.append(TO_LETTER[ch]); subs += 1
            else:
                return None
        else:
            if ch.isdigit():
                out.append(ch)
            elif ch in TO_DIGIT:
                out.append(TO_DIGIT[ch]); subs += 1
            else:
                return None
    return "".join(out), subs


def plate_fix(text):
    """Best parse of text as STATE(2 letters) + RTO(1-2 digits) + SERIES(0-3 letters) + NUMBER(1-4 digits),
    using the fewest character-confusion substitutions. Returns cleaned text unchanged if nothing parses."""
    s = re.sub(r"[^A-Z0-9]", "", (text or "").upper())
    if len(s) < 4:
        return s
    best = None
    for start in range(0, len(s) - 3):            # allow junk before the plate (e.g. 'IND')
        for end in range(len(s), start + 3, -1):  # and after it
            t = s[start:end]
            for r in (1, 2):
                for se in (0, 1, 2, 3):
                    n = len(t) - 2 - r - se
                    if not 1 <= n <= 4:
                        continue
                    parts = [_fit(t[:2], "L"), _fit(t[2:2 + r], "D"), _fit(t[2 + r:2 + r + se], "L") if se else ("", 0),
                             _fit(t[2 + r + se:], "D")]
                    if any(p is None for p in parts) or parts[0][0] not in STATES:
                        continue
                    subs = sum(p[1] for p in parts)
                    dropped = len(s) - len(t)
                    # prefer: full-length plates (4-digit number), fewer substitutions, less dropped text
                    key = (n != 4, subs, dropped, -len(t))
                    if best is None or key < best[0]:
                        best = (key, "".join(p[0] for p in parts))
    # Indian plates are 8-10 characters; a shorter "parse" is a guess built from fragments, so keep the raw text.
    return best[1] if best and len(best[1]) >= 8 else s


def rejoin(lines):
    """Join ALL of Mirage's text pieces in reading order (rows by vertical centre for two-line
    plates, then left to right) and drop the 'IND' badge. The notebook instead kept only
    pieces containing digits, which turned ['KL','07','AB','1234'] into '071234' (made-up example)."""
    pieces = sorted(lines, key=lambda t: ((t["bbox"][1] + t["bbox"][3]) / 2, t["bbox"][0]))
    rows = []
    for t in pieces:
        cy, h = (t["bbox"][1] + t["bbox"][3]) / 2, t["bbox"][3] - t["bbox"][1]
        if rows and abs(cy - rows[-1][0]) < 0.5 * max(h, 1):
            rows[-1][1].append(t)
        else:
            rows.append([cy, [t]])
    s = "".join(t["string"] for _, g in rows for t in sorted(g, key=lambda t: t["bbox"][0]))
    return re.sub(r"IND", "", re.sub(r"[^A-Z0-9]", "", s.upper()))


def load_mirage():
    rows = list(csv.DictReader(open(SRC / "crop_ocr.csv", encoding="utf-8-sig")))
    ms, lines = {}, {}
    for line in open(SRC / "raw_outputs.jsonl", encoding="utf-8"):
        r = json.loads(line)
        if r["stage"] == "crop":
            key = (r["image_name"], str(r["region"]))
            ms[key] = r["ms"]
            lines[key] = r["result"].get("text", [])
    gt = [(r["image_name"], r["box_number"], r["plate_text"]) for r in rows]
    raw = {(r["image_name"], r["box_number"]): (r["predicted_text"], ms.get((r["image_name"], r["box_number"])))
           for r in rows}
    fixed = {k: (plate_fix(v[0]), v[1]) for k, v in raw.items()}
    rejoined = {k: (rejoin(lines.get(k, [])), v[1]) for k, v in raw.items()}
    rejoined_fixed = {k: (plate_fix(v[0]), v[1]) for k, v in rejoined.items()}
    return gt, {"mirage_raw": raw, "mirage_plate_fixed": fixed,
                "mirage_rejoined": rejoined, "mirage_rejoined_plate_fixed": rejoined_fixed}


def load_baselines():
    models = {}
    d = SRC / "baselines"
    for p in sorted(d.glob("*.csv")) if d.exists() else []:
        models[p.stem] = {(r["image_name"], str(r["box_number"])): (r.get("predicted_text", ""),
                                                                    float(r["ms"]) if r.get("ms") else None)
                          for r in csv.DictReader(open(p, encoding="utf-8-sig"))}
    return models


def main():
    gt, models = load_mirage()
    for name, preds in load_baselines().items():
        # same post-processing for every model, so the comparison stays fair
        models[name] = preds
        models[f"{name}_plate_fixed"] = {k: (plate_fix(v[0]), v[1]) for k, v in preds.items()}
    names = list(models)
    OUT.mkdir(parents=True, exist_ok=True)

    with open(OUT / "anpr_comparison.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        hdr = ["image_name", "box_number", "plate_text"]
        for n in names:
            hdr += [f"{n}_predicted", f"{n}_exact_match", f"{n}_edit_distance"]
        hdr.append("best_model")
        w.writerow(hdr)
        for img, box, truth in gt:
            row, dists = [img, box, truth], {}
            for n in names:
                pred = models[n].get((img, box), ("", None))[0] or ""
                dist = edit_distance(pred, truth)
                dists[n] = dist
                row += [pred, int(pred == truth), dist]
            low = min(dists.values())
            winners = [n for n, v in dists.items() if v == low]
            row.append("tie" if len(winners) == len(names) else "/".join(winners))
            w.writerow(row)

    summary = []
    total_chars = sum(len(t) for _, _, t in gt)
    for n in names:
        preds = [(models[n].get((i, b), ("", None))[0] or "", t) for i, b, t in gt]
        dists = [edit_distance(p, t) for p, t in preds]
        lat = [v[1] for v in models[n].values() if v[1] is not None]
        summary.append({
            "model": n,
            "n_plates": len(gt),
            "exact_matches": sum(p == t for p, t in preds),
            "exact_match_rate": round(sum(p == t for p, t in preds) / len(gt), 4),
            "within_1_char": sum(d <= 1 for d in dists),
            "cer": round(sum(dists) / total_chars, 4),
            "char_accuracy": round(1 - sum(dists) / total_chars, 4),
            "empty_outputs": sum(p == "" for p, _ in preds),
            "valid_plate_format": sum(bool(re.fullmatch(r"[A-Z]{2}\d{1,2}[A-Z]{0,3}\d{1,4}", p)) and p[:2] in STATES
                                      for p, _ in preds),
            "median_latency_ms": round(statistics.median(lat), 1) if lat else "N/A",
        })
    with open(OUT / "anpr_summary_comparison.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)

    # Mirage's full-image scan numbers (no crop given) from summary.json, for reference
    s = json.loads((SRC / "summary.json").read_text())
    print("Mirage full-image scan (from summary.json): plate-text recall "
          f"{s['annotated_candidate_recall']['matched']}/{s['annotated_candidate_recall']['total']}, end-to-end exact "
          f"{s['annotated_end_to_end_exact_match']['matched']}/{s['annotated_end_to_end_exact_match']['total']}, "
          f"median {s['inference_timings']['scan']['median_ms']:.0f} ms/image")
    for r in summary:
        print(r)


if __name__ == "__main__":
    main()
