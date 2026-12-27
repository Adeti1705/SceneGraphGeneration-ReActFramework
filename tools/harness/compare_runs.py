#!/usr/bin/env python3
"""Compare harness runs against a reference run. No model calls.

Needs metrics_report.json in every run folder (made by report_metrics.py, see the runbook).

Outputs (in --out):
  results.md / results.csv : one row per run: strict and lenient Triplet R@0.5 (macro over
      videos, as report_metrics.py), relation precision, paired difference vs the reference
      with a 95% bootstrap interval, frames, model calls, focus use, gate refusals, guard removals
  decisions                : KEEP when the lenient interval is above 0 AND strict recall and
      relation precision do not fall; otherwise DROP (the plan's decision rule)
  frontier.png             : lenient recall per run in run order, kept runs joined (like RSI)
  recall_vs_frames.png     : lenient recall vs frames sent per video (Pareto view)

Example:
  python -m tools.harness.compare_runs --reference output/dev_aditi \
      --runs output/dev_base output/dev_base_no_focus output/dev_base_scout --out output/harness/compare
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np


def per_video(run: Path, criterion: str, tiou=0.5):
    rep = run / "metrics_report.json"
    if not rep.is_file():
        sys.exit(f"{rep} missing: run  python report_metrics.py --pred_dir {run} --gt_file <PVSG json>  first")
    m = json.loads(rep.read_text())
    out = {}
    for vid, v in m["per_video"].items():
        for r in v["rows"]:
            if r["criterion"] == criterion and abs(float(r["tiou"]) - tiou) < 1e-6:
                npred = v["meta"].get("pred_relations") or 0
                out[vid] = {"recall": r["triplet_recall"] or 0.0, "matched": r["triplet_matched"],
                            "precision": (r["triplet_matched"] / npred) if npred else 0.0}
    return out


def run_logs(run: Path):
    """Per-video frames, model calls, focus use and guard removals from the saved logs."""
    frames, calls, focus, gate, removed, steps = [], [], [], [], [], []
    for traj in run.glob("*/*/trajectory.json"):
        t = json.loads(traj.read_text())
        st = t.get("steps", [])
        steps.append(len(st))
        f = c = fo = 0
        for s in st:
            ex = s.get("extra") or s  # saved trajectories keep the step details at the top level
            f += int(ex.get("num_frames") or 0)
            c += len(ex.get("model_calls") or [])
            act = s.get("action") or {}
            name = act.get("function", act.get("function_name"))
            fo += int(name == "focus" and not ex.get("harness_refused"))
        frames.append(f)
        calls.append(c)
        focus.append(fo)
        h = traj.parent / "harness_log.json"
        if h.is_file():
            hl = json.loads(h.read_text())
            gate.append(len(hl.get("answer_gate_refusals") or []))
            removed.append(len(((hl.get("answer_guard") or {}).get("guard_removed")) or []))
    mean = lambda x: round(float(np.mean(x)), 2) if x else None  # noqa: E731
    return {"frames": mean(frames), "model_calls": mean(calls), "focus": mean(focus), "steps": mean(steps),
            "gate_refusals": mean(gate), "guard_removed": mean(removed), "videos_logged": len(frames)}


def paired(ref: dict, new: dict, key="recall", n_boot=10000, seed=0):
    vids = sorted(set(ref) & set(new))
    if not vids:
        return None
    d = np.array([new[v][key] - ref[v][key] for v in vids])
    rng = np.random.default_rng(seed)
    boots = d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"videos": len(vids), "diff": 100 * d.mean(), "lo": 100 * lo, "hi": 100 * hi}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference", required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", default="output/harness/compare")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    ref = Path(args.reference)
    R = {c: per_video(ref, c) for c in ("strict", "lenient")}
    rows = []
    for run in [ref] + [Path(r) for r in args.runs]:
        S, L = per_video(run, "strict"), per_video(run, "lenient")
        common = sorted(set(S) & set(R["strict"]))
        row = {"run": run.name, "videos": len(S),
               "strict_R@0.5": round(100 * np.mean([S[v]["recall"] for v in S]), 1) if S else None,
               "lenient_R@0.5": round(100 * np.mean([L[v]["recall"] for v in L]), 1) if L else None,
               "strict_precision": round(100 * np.mean([S[v]["precision"] for v in S]), 1) if S else None}
        row.update(run_logs(run))
        if run != ref:
            pl, ps = paired(R["lenient"], L), paired(R["strict"], S)
            pp = paired(R["strict"], S, key="precision")
            row["lenient_diff"] = f"{pl['diff']:+.1f} [{pl['lo']:+.1f}, {pl['hi']:+.1f}]" if pl else None
            row["strict_diff"] = f"{ps['diff']:+.1f} [{ps['lo']:+.1f}, {ps['hi']:+.1f}]" if ps else None
            row["precision_diff"] = f"{pp['diff']:+.1f}" if pp else None
            keep = bool(pl and pl["lo"] > 0 and ps and ps["diff"] >= 0 and pp and pp["diff"] >= 0)
            row["decision"] = "KEEP" if keep else "DROP"
            row["paired_videos"] = len(common)
        else:
            row["decision"] = "reference"
        rows.append(row)

    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(out / "results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    show = ["run", "videos", "strict_R@0.5", "lenient_R@0.5", "lenient_diff", "strict_diff", "precision_diff",
            "decision", "frames", "model_calls", "focus", "gate_refusals", "guard_removed"]
    md = ["| " + " | ".join(show) + " |", "|" + "---|" * len(show)]
    md += ["| " + " | ".join("" if r.get(k) is None else str(r.get(k)) for k in show) + " |" for r in rows]
    (out / "results.md").write_text("\n".join(md) + "\n\nDiffs are paired over the same videos, 95% bootstrap interval. "
                                    "KEEP = lenient interval above 0, strict recall and precision not lower.\n")
    print("\n".join(md))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        names = [r["run"] for r in rows]
        y = [r["lenient_R@0.5"] or 0 for r in rows]
        fig, ax = plt.subplots(figsize=(max(5, 0.9 * len(rows)), 3.2))
        ax.scatter(range(len(rows)), y, c=["#2a6" if r["decision"] in ("KEEP", "reference") else "#999" for r in rows])
        best, fx, fy = -1, [], []
        for i, (r, v) in enumerate(zip(rows, y)):
            if r["decision"] in ("KEEP", "reference") and v > best:
                best = v
                fx.append(i)
                fy.append(v)
        ax.step(fx, fy, where="post", color="#2a6")
        ax.set_xticks(range(len(rows)))
        ax.set_xticklabels(names, rotation=30, ha="right", fontsize=7)
        ax.set_ylabel("lenient Triplet R@0.5 (%)")
        ax.set_title("Frontier (green = kept)")
        fig.tight_layout()
        fig.savefig(out / "frontier.png", dpi=150)
        fig, ax = plt.subplots(figsize=(4.5, 3.2))
        for r in rows:
            if r.get("frames") is not None:
                ax.scatter(r["frames"], r["lenient_R@0.5"] or 0)
                ax.annotate(r["run"], (r["frames"], r["lenient_R@0.5"] or 0), fontsize=6)
        ax.set_xlabel("frames sent per video")
        ax.set_ylabel("lenient Triplet R@0.5 (%)")
        fig.tight_layout()
        fig.savefig(out / "recall_vs_frames.png", dpi=150)
    except ImportError:
        print("matplotlib not installed: plots skipped")
    print("saved", out)


if __name__ == "__main__":
    main()
