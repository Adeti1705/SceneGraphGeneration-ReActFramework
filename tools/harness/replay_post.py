#!/usr/bin/env python3
"""Replay the code-only final-graph rules on a finished run. No model calls, no judge calls.

S1 (--static_prior), S2 (--spatial_evidence N) and the base time rule (--time_pad) only change
the final graph AFTER the answer step. So applying them to a finished run gives exactly what a
new agent run with the same answers would give, at no cost. The relation labels do not change
(relations are only removed or re-timed), so each video's saved semantic_alignment.json still
covers every label pair and report_metrics.py can score the copy without the judge.

The copy keeps the source run's trajectories (so model calls and frames stay those of the
source run). It removes the stale evaluation.json / relation_diagnostics.json / metrics_report.json.

Examples:
  # S1 and S2 on the new base run
  python -m tools.harness.replay_post --run output/dev/base --out output/dev/s1_static --gt_file "./datasets/PVSG dev80.json" --static_prior
  python -m tools.harness.replay_post --run output/dev/base --out output/dev/s2_spatial3 --gt_file "./datasets/PVSG dev80.json" --spatial_evidence 3
  # the base time rule alone on Aditi's ref run (the offline check behind the new base)
  python -m tools.harness.replay_post --run output/dev/ref --out output/dev/ref_pad2 --gt_file "./datasets/PVSG dev80.json" --time_pad 2
  python report_metrics.py --pred_dir output/dev/s1_static --gt_file "./datasets/PVSG dev80.json"
"""
import argparse
import ast
import copy
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from videoseek.harness.ledger import Ledger  # noqa: E402
from videoseek.harness.post import postprocess_graph  # noqa: E402

STALE = ("evaluation.json", "relation_diagnostics.json")


def _lit(x):
    try:
        return ast.literal_eval(x) if isinstance(x, str) else x
    except Exception:
        return x


def _flat_objects(cats):
    if isinstance(cats, dict) and ("thing" in cats or "stuff" in cats):
        return list(cats.get("thing", [])) + list(cats.get("stuff", []))
    return [str(c) for c in cats] if isinstance(cats, list) else []


def ledger_from_trajectory(traj: dict, objs, preds, duration):
    led = Ledger(objs, preds, duration=duration, map_names=True)
    for s in traj.get("steps", []):
        ex = s.get("extra") or s
        a = _lit(s.get("action")) or {}
        tool = a.get("function", a.get("function_name")) if isinstance(a, dict) else None
        if tool not in ("overview", "skim", "focus"):
            continue
        trip = _lit(ex.get("reply_triplets")) or []
        win = _lit(ex.get("used_window"))
        ft = _lit(ex.get("frame_times"))
        led.add_reply(trip if isinstance(trip, list) else [], tool, int(s.get("step_id") or 0),
                      window=win if isinstance(win, list) else None, frame_times=ft if isinstance(ft, list) else None)
    return led


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="finished run folder (e.g. output/dev/base)")
    ap.add_argument("--out", required=True, help="new run folder to write")
    ap.add_argument("--gt_file", required=True, help="PVSG json (for the reference word lists)")
    ap.add_argument("--time_pad", type=float, default=None, help="seconds; default = the source run's setting")
    ap.add_argument("--static_prior", action="store_true", help="S1")
    ap.add_argument("--spatial_evidence", type=int, default=0, help="S2 (e.g. 3)")
    ap.add_argument("--force", action="store_true", help="overwrite --out")
    args = ap.parse_args()

    src, out = Path(args.run), Path(args.out)
    if out.exists():
        if not args.force:
            sys.exit(f"{out} exists (use --force to overwrite)")
        shutil.rmtree(out)
    shutil.copytree(src, out)
    (out / "metrics_report.json").unlink(missing_ok=True)

    gt = json.loads(Path(args.gt_file).read_text(encoding="utf-8"))
    objs, preds = _flat_objects(gt.get("objects", {})), list(gt.get("relations", []) or [])

    n = changed = 0
    totals = {"relations_in": 0, "relations_out": 0, "spatial_dropped": 0, "static_whole_video": 0}
    for vd in sorted(p.parent for p in out.glob("*/*/trajectory.json")):
        raw_path = vd / "scenegraph_raw.json"
        if not raw_path.is_file():
            continue  # crashed video: stays crashed (scored as 0)
        raw = json.loads(raw_path.read_text(encoding="utf-8"))
        alog = json.loads((vd / "answer_log.json").read_text()) if (vd / "answer_log.json").is_file() else {}
        hlog = json.loads((vd / "harness_log.json").read_text()) if (vd / "harness_log.json").is_file() else {}
        before = alog.get("graph_before_harness_post")
        graph = copy.deepcopy(before) if isinstance(before, dict) else copy.deepcopy(raw)
        info = json.loads((vd / "video_info.json").read_text()) if (vd / "video_info.json").is_file() else {}
        duration = float(info.get("duration") or (raw.get("meta") or {}).get("duration") or 0.0)
        pad = args.time_pad
        if pad is None:
            pad = float(((hlog.get("settings") or {}).get("time_pad")) or 0.0)
        led = ledger_from_trajectory(json.loads((vd / "trajectory.json").read_text()), objs, preds, duration)
        graph, report = postprocess_graph(graph, led, duration=duration, time_pad=pad,
                                          static_prior=args.static_prior, spatial_min=args.spatial_evidence)
        new = dict(raw)
        new["objects"] = graph.get("objects", raw.get("objects"))
        new["relations_seconds"] = graph["relations_seconds"]
        changed += int(new["relations_seconds"] != raw.get("relations_seconds"))
        raw_path.write_text(json.dumps(new, indent=2, ensure_ascii=False), encoding="utf-8")
        for f in STALE:
            (vd / f).unlink(missing_ok=True)
        hlog["post"] = report
        hlog["replayed_from"] = str(src)
        (vd / "harness_log.json").write_text(json.dumps(hlog, indent=2, ensure_ascii=False), encoding="utf-8")
        n += 1
        totals["relations_in"] += report["relations_in"]
        totals["relations_out"] += report["relations_out"]
        totals["spatial_dropped"] += len(report["spatial_dropped"])
        totals["static_whole_video"] += report["static_whole_video"]

    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    except Exception:
        commit = None
    info = {"source_run": str(src), "time_pad": args.time_pad, "static_prior": args.static_prior,
            "spatial_evidence": args.spatial_evidence, "videos": n, "videos_changed": changed,
            "git_commit": commit, **totals}
    (out / "replay_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(json.dumps(info, indent=2))
    print(f"now score it:  python report_metrics.py --pred_dir {out} --gt_file \"{args.gt_file}\"")


if __name__ == "__main__":
    main()
