#!/usr/bin/env python3
"""Offline photo coverage for the overview and skim photo choice. No model calls, no API cost.

Question: with the SAME number of photos, which method puts at least one photo inside more human
relations, and how close does a photo come to each start and end? Split by relation length
(short < 4.6 s / long), by kind (action / spatial) and by where the relation is (start / middle /
end third), because the misses are concentrated in short relations and at the start and end.

Methods: uniform (evenly spaced, like today), scout (hand-made change peaks), scores (per-second
score files of S7 or S8, --frame_scores_dir; only the videos that have a file are counted).

Example (dev80 = the tuning set; never run this on the test videos while choosing):
  python -m tools.harness.coverage_check --dataset_root ./datasets --gt_file "./datasets/PVSG dev80.json" \
      --split dev80 --frame_scores_dir s8_out/scores/stage_final --budgets 8,16,24 --out output/harness/coverage5
"""
import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.harness.common import SHORT_SECONDS, cached_base_scan, find_videos, load_gt  # noqa: E402
from videoseek.harness.frames import finish_scan, load_score_scan, plan_times, plan_times_scores  # noqa: E402
from videoseek.harness.relation_kinds import kind  # noqa: E402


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
    ap.add_argument("--split", default="dev80")
    ap.add_argument("--frame_scores_dir", default=None, help="score files <video_id>.json (S7 or S8)")
    ap.add_argument("--scores_name", default="scores", help="name of the scores method in the table")
    ap.add_argument("--budgets", default="8,16,24,32", help="frames per video to compare at")
    ap.add_argument("--scan_features", default="auto", choices=["auto", "clip", "pixels"])
    ap.add_argument("--cache_dir", default="output/harness/scan_cache")
    ap.add_argument("--out", default="output/harness/coverage")
    args = ap.parse_args()
    if args.split in ("val", "test"):
        sys.exit("coverage is for choosing: run it on a tuning split, never on the final test")

    gt_data, gt = load_gt(args.gt_file)
    vids = find_videos(args.dataset_root, gt_data, args.datasets.split(","), args.split)
    budgets = [int(x) for x in args.budgets.split(",")]
    methods = ["uniform", "scout"] + ([args.scores_name] if args.frame_scores_dir else [])

    # counts[(subset, method, budget, group)] = [covered, total]
    counts = defaultdict(lambda: [0, 0, 0.0])
    for i, (ds, vid, path) in enumerate(vids, 1):
        rels = gt.get(vid, {}).get("relations", [])
        if not rels:
            continue
        base = cached_base_scan(path, args.cache_dir, args.scan_features)
        dur = base["duration"]
        scout = finish_scan(base, "scout")
        sc = load_score_scan(args.frame_scores_dir, vid, dur) if args.frame_scores_dir else None
        has_scores = sc is not None and sc.get("method") == "scores"
        for n in budgets:
            chosen = {"uniform": uniform_times(dur, n)}
            chosen["scout"], _ = plan_times(scout, 0.0, dur, n, "overview")
            if has_scores:
                chosen[args.scores_name], _ = plan_times_scores(sc, 0.0, dur, n)
            for m in methods:
                if m not in chosen:
                    continue
                for s_, p, o, spans in rels:
                    groups = ["all", "short" if sum(b - a for a, b in spans) < SHORT_SECONDS else "long",
                              kind(p), third(spans, dur) + " third", ds]
                    hit = covered(spans, chosen[m])
                    # nearest photo to each start and end (seconds)
                    ends = [x for a, b in spans for x in (a, b)]
                    dist = float(np.mean([min(abs(x - t) for t in chosen[m]) for x in ends]))
                    for g in groups:
                        for sub in (("scored" if has_scores else "no_scores"), "all"):
                            c = counts[(sub, m, n, g)]
                            c[0] += int(hit)
                            c[1] += 1
                            c[2] += dist
        if i % 25 == 0:
            print(f"  {i}/{len(vids)} videos")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = [{"subset": k[0], "method": k[1], "frames": k[2], "group": k[3], "covered": v[0], "relations": v[1],
             "coverage_pct": round(100 * v[0] / v[1], 1) if v[1] else None,
             "mean_s_to_nearest_photo": round(v[2] / v[1], 2) if v[1] else None} for k, v in sorted(counts.items())]
    with open(out / "coverage.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    # short markdown summary: videos with score files (all videos if no scores), every budget
    groups = ["all", "short", "long", "action", "spatial", "start third", "middle third", "end third"]
    lines = ["# Photo coverage (% of human relations with >= 1 photo inside; in brackets: mean seconds "
             "from a start/end to the nearest photo)", ""]
    subs = ["scored"] if args.frame_scores_dir else ["all"]
    for sub in subs:
        lines += [f"## {sub} videos", "", "| photos | method | " + " | ".join(groups) + " |",
                  "|---|---|" + "---|" * len(groups)]
        for n in budgets:
            for m in methods:
                vals = []
                for g in groups:
                    c = counts.get((sub, m, n, g))
                    vals.append(f"{100 * c[0] / c[1]:.1f} ({c[2] / c[1]:.1f})" if c and c[1] else "-")
                lines.append(f"| {n} | {m} | " + " | ".join(vals) + " |")
        lines.append("")
    (out / "coverage.md").write_text("\n".join(lines))
    print("\n".join(lines))
    print("saved", out / "coverage.csv")


if __name__ == "__main__":
    main()
