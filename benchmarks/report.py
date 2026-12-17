"""Build CSV summaries and a standalone local LuSNAR viewer (no server needed)."""
import argparse
import base64
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, median


def read(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def group(rows, keys):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in keys)].append(row)
    return groups


def summarize(rows, matching=False):
    keys = ["case", "detector"] + (["matcher"] if matching else [])
    numeric = (["raw", "scored", "correct", "correct1", "correct_near20", "correct_cells"]
               if matching else ["extracted", "near20", "cells", "cells3", "visible", "repeated"])
    timings = ["pair_ms", "match_ms"] if matching else ["extract_ms"]
    result = []
    for subset, data in group(rows, keys).items():
        row = dict(zip(keys, subset))
        row["n"] = len(data)
        for key in numeric:
            row[key] = round(mean(int(r[key]) for r in data), 3)
        for key in timings:
            row[key] = round(median(float(r[key]) for r in data), 3)
        num, den = ("correct", "scored") if matching else ("repeated", "visible")
        total = sum(int(r[den]) for r in data)
        row["percent"] = round(100 * sum(int(r[num]) for r in data) / total, 3) if total else None
        result.append(row)
    return result


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def build(out, public=None):
    cfg = json.loads((out / "config.json").read_text())
    f = read(out / "features.csv")
    m = read(out / "matches.csv")
    fs, ms = summarize(f), summarize(m, True)
    write_csv(out / "feature_summary.csv", fs)
    write_csv(out / "match_summary.csv", ms)
    t = out / "tracks_summary.csv"
    data = dict(config=cfg, features=fs, matches=ms, tracks=read(t) if t.exists() else [], examples={})
    if public:
        render(data, public)
    for seq in cfg["sequences"]:
        frame = cfg["frames"][0]
        for gap, case in [(0, "stereo"), (1, "t+1"), (3, "t+3")]:
            prefix = out / f"Moon_{seq}_{frame}_{gap}"
            if not prefix.with_suffix(".json").exists():
                continue
            images = [base64.b64encode(Path(f"{prefix}_{side}.png").read_bytes()).decode("ascii")
                      for side in ("A", "B")]
            examples = json.loads(prefix.with_suffix(".json").read_text())
            for row in f:
                if (int(row["sequence"]), int(row["frame"]), row["case"]) == (seq, frame, case):
                    examples[row["detector"]]["feature"] = row
            data["examples"][f"{seq}/{case}"] = {"images": images, "methods": examples}
    render(data, out / "LuSNAR.html")


def render(data, destination):
    text = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    template = Path(__file__).with_name("viewer.html").read_text(encoding="utf-8")
    destination.write_text(template.replace("/*DATA*/null", text), encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--public", type=Path, help="Write a second report containing only summary tables")
    args = p.parse_args()
    build(args.output, args.public)
