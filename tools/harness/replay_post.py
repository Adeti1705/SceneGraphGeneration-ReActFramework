#!/usr/bin/env python3
"""Replay the version 5 never-seen-together check on a finished run. No model calls, no judge.

The check only changes the final graph AFTER the answer step (it removes relations, never adds
or re-times), so applying it to a finished run gives exactly what a new run with the same answers
would give, at no cost. The relation labels do not change, so each video's saved
semantic_alignment.json still covers every label pair and report_metrics.py can score the copy
without the judge.

Uses: (a) the check on Aditi's ref run or any older run; (b) a --base_v5 run WITHOUT the check
(--seen_check off), instead of a second agent run.

The copy keeps the source run's trajectories (model calls and photos stay those of the source
run). It removes the stale evaluation.json and metrics_report.json, and keeps only the human
labels ("ground_truth") in relation_diagnostics.json (compare_runs.py needs them for the flip test).
A run made with S4 (--focus_check) cannot be replayed: its checks were model calls.

Examples:
  python -m tools.harness.replay_post --run output/dev/ref --out output/dev/ref_seen --seen_check on
  python -m tools.harness.replay_post --run output/dev5/v5_base --out output/dev5/v5_noseen --seen_check off
  python report_metrics.py --pred_dir output/dev/ref_seen --gt_file "./datasets/PVSG dev80.json"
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

from videoseek.harness.post import postprocess_graph  # noqa: E402

STALE = ("evaluation.json",)


def _lit(x):
    try:
        return ast.literal_eval(x) if isinstance(x, str) else x
    except Exception:
        return x


def reply_texts_from_trajectory(traj: dict) -> list:
    out = []
    for st in traj.get("steps", []):
        ex = st.get("extra") or st
        a = _lit(st.get("action")) or {}
        tool = a.get("function", a.get("function_name")) if isinstance(a, dict) else None
        if tool in ("overview", "skim", "focus"):
            txt = ex.get("vlm_reply_full")
            if txt is None:
                txt = st.get("observation") or ""
            out.append(str(txt))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="finished run folder (e.g. output/dev/base)")
    ap.add_argument("--out", required=True, help="new run folder to write")
    ap.add_argument("--seen_check", required=True, choices=["on", "off"],
                    help="on = remove relations whose subject and object never appear together in one tool reply")
    ap.add_argument("--force", action="store_true", help="overwrite --out")
    args = ap.parse_args()

    src, out = Path(args.run), Path(args.out)
    if out.exists():
        if not args.force:
            sys.exit(f"{out} exists (use --force to overwrite)")
        shutil.rmtree(out)
    shutil.copytree(src, out)
    (out / "metrics_report.json").unlink(missing_ok=True)


    n = changed = 0
    totals = {"relations_in": 0, "relations_out": 0, "never_seen_together": 0}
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
        settings = hlog.get("settings") or {}
        if int(settings.get("focus_check") or 0) > 0:
            sys.exit(f"{vd}: this run used S4 (--focus_check); its checks were model calls and cannot be replayed")
        traj = json.loads((vd / "trajectory.json").read_text())
        graph, report = postprocess_graph(graph, reply_texts_from_trajectory(traj), duration=duration,
                                          seen_check=(args.seen_check == "on"))
        new = dict(raw)
        new["objects"] = graph.get("objects", raw.get("objects"))
        new["relations_seconds"] = graph["relations_seconds"]
        changed += int(new["relations_seconds"] != raw.get("relations_seconds"))
        raw_path.write_text(json.dumps(new, indent=2, ensure_ascii=False), encoding="utf-8")
        diag = vd / "relation_diagnostics.json"
        if diag.is_file():  # keep the human labels, drop the match results of the source run
            rows = [{"ground_truth": r.get("ground_truth"), "match_fields": "removed by replay_post (stale)"}
                    for r in json.loads(diag.read_text(encoding="utf-8"))]
            diag.write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")
        for f in STALE:
            (vd / f).unlink(missing_ok=True)
        hlog["post"] = report
        hlog["replayed_from"] = str(src)
        (vd / "harness_log.json").write_text(json.dumps(hlog, indent=2, ensure_ascii=False), encoding="utf-8")
        n += 1
        totals["relations_in"] += report["relations_in"]
        totals["relations_out"] += report["relations_out"]
        totals["never_seen_together"] += len(report["never_seen_together"])

    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    except Exception:
        commit = None
    info = {"source_run": str(src), "seen_check": args.seen_check, "videos": n, "videos_changed": changed,
            "git_commit": commit, **totals}
    (out / "replay_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(json.dumps(info, indent=2))
    print(f"now score it:  python report_metrics.py --pred_dir {out} --gt_file <the run's GT file>")


if __name__ == "__main__":
    main()
