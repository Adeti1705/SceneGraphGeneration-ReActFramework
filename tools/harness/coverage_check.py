#!/usr/bin/env python3
"""Stage 0: offline frame coverage. No model calls, no API cost.

Question: with the SAME number of frames, which method puts at least one frame inside more
human relations? Split by relation length (short < 4.6 s / long) and by where the relation is
(start / middle / end third of the video), because Test 1 showed never-seen misses are
concentrated in short relations (30%) and in the start (15%) and end (19%) thirds (middle 4%).

Methods: uniform (evenly spaced, like today), scout (busy score), learned (needs --frame_scorer;
counted only on dev videos, because the scorer was trained on the rest).

Example:
  python -m tools.harness.coverage_check --dataset_root ./datasets \
      --gt_file "./datasets/PVSG dataset.json" --split train \
      --dev_run output/interp40_base --frame_scorer output/harness/frame_scorer.json \
      --budgets 8,16,24,32 --out output/harness/coverage
"""
import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.harness.common import SHORT_SECONDS, cached_base_scan, dev_ids_from_run, find_videos, load_gt  # noqa: E402
from videoseek.harness.frames import finish_scan, load_scorer, plan_times  # noqa: E402


def uniform_times(duration, n):
    return list(np.linspace(0.0, duration, n)) if n > 1 else [duration / 2]


def covered(spans, times):
    return any(a <= t <= b for a, b in spans for t in times)


def third(spans, duration):
    mid = (spans[0][0] + spans[-1][1]) / 2
    x = mid / max(duration, 1e-6)
    return "start" if x < 1 / 3 else ("end" if x > 2 / 3 else "middle")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset_root", default="./datasets")
    ap.add_argument("--gt_file", default="./datasets/PVSG dataset.json")
    ap.add_argument("--datasets", default="vidor,epic_kitchen,ego4d")
    ap.add_argument("--split", default="train")
    ap.add_argument("--dev_run", required=True, help="finished run with the 40 dev videos (e.g. output/interp40_base)")
    ap.add_argument("--frame_scorer", default=None)
    ap.add_argument("--budgets", default="8,16,24,32", help="frames per video to compare at")
    ap.add_argument("--scan_features", default="auto", choices=["auto", "clip", "pixels"])
    ap.add_argument("--cache_dir", default="output/harness/scan_cache")
    ap.add_argument("--out", default="output/harness/coverage")
    args = ap.parse_args()
    if args.split == "val":
        sys.exit("Stage 0 runs on train only")

    gt_data, gt = load_gt(args.gt_file)
    dev = dev_ids_from_run(args.dev_run)
    vids = find_videos(args.dataset_root, gt_data, args.datasets.split(","), args.split)
    scorer = load_scorer(args.frame_scorer) if args.frame_scorer else None
    budgets = [int(x) for x in args.budgets.split(",")]
    methods = ["uniform", "scout"] + (["learned"] if scorer else [])

    # counts[(subset, method, budget, group)] = [covered, total]
    counts = defaultdict(lambda: [0, 0])
    for i, (ds, vid, path) in enumerate(vids, 1):
        rels = gt.get(vid, {}).get("relations", [])
        if not rels:
            continue
        base = cached_base_scan(path, args.cache_dir, args.scan_features)
        dur = base["duration"]
        subset = "dev" if vid in dev else "rest"
        scans = {"scout": finish_scan(base, "scout")}
        if scorer:
            scans["learned"] = finish_scan(base, "learned", scorer=scorer)
        for n in budgets:
            chosen = {"uniform": uniform_times(dur, n)}
            for m, sc in scans.items():
                chosen[m], _ = plan_times(sc, 0.0, dur, n, "overview")
            for m in methods:
                if m == "learned" and subset != "dev":
                    continue  # in-sample for the scorer: not reported
                for s, p, o, spans in rels:
                    groups = ["all", "short" if sum(b - a for a, b in spans) < SHORT_SECONDS else "long",
                              third(spans, dur) + " third", ds]
                    hit = covered(spans, chosen[m])
                    for g in groups:
                        for sub in (subset, "all"):
                            if m == "learned" and sub == "all":
                                continue
                            c = counts[(sub, m, n, g)]
                            c[0] += int(hit)
                            c[1] += 1
        if i % 25 == 0:
            print(f"  {i}/{len(vids)} videos")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = [{"subset": k[0], "method": k[1], "frames": k[2], "group": k[3], "covered": v[0], "relations": v[1],
             "coverage_pct": round(100 * v[0] / v[1], 1) if v[1] else None} for k, v in sorted(counts.items())]
    with open(out / "coverage.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    # short markdown summary: dev subset, all groups, every budget
    groups = ["all", "short", "long", "start third", "middle third", "end third"]
    lines = ["# Stage 0: frame coverage (% of human relations with >= 1 frame inside)", ""]
    for sub in ("dev", "all"):
        ms = [m for m in methods if not (m == "learned" and sub == "all")]
        lines += [f"## {sub} videos", "", "| frames | method | " + " | ".join(groups) + " |",
                  "|---|---|" + "---|" * len(groups)]
        for n in budgets:
            for m in ms:
                vals = []
                for g in groups:
                    c = counts.get((sub, m, n, g))
                    vals.append(f"{100 * c[0] / c[1]:.1f}" if c and c[1] else "-")
                lines.append(f"| {n} | {m} | " + " | ".join(vals) + " |")
        lines.append("")
    lines.append(f"scan features: {sorted({cached_base_scan(p, args.cache_dir, args.scan_features).get('features') for _, _, p in vids[:3]})}")
    (out / "coverage.md").write_text("\n".join(lines))
    print("\n".join(lines))
    print("saved", out / "coverage.csv")


if __name__ == "__main__":
    main()
