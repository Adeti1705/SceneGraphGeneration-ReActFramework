#!/usr/bin/env python3
"""
analyze_agent_trajectories.py
-----------------------------
Computes execution & coverage diagnostics from VideoSeek agent trajectories:
1. Tool Call Volume:
   - Macro Count: Mean calls per video (sum(calls) / N).
   - Macro Share (%): Per-video tool percentage (calls_v / steps_v), averaged across N videos.
   - Separate columns for Overview, Skim, and Focus calls.
2. Skim Span Duration (Macro-Averaged):
   - Skim Mean Span: average exploratory window duration.
3. Temporal Coverage (%):
   - Union of [skim, focus] intervals / total video duration, macro-averaged.
4. Overlap / Redundancy (%):
   - Redundancy (%): (Gross inspection time - Unique covered time) / Unique covered time.
5. Inspection Density (Calls/Min):
   - Calls per 60 seconds of video footage.
Supports dataset subset breakdowns (PVSG: VidOR, Epic-Kitchens, Ego4D; SVG2: VSPW, SA-V).
"""

import argparse
import json
import math
from pathlib import Path
from collections import Counter


def merge_intervals(intervals: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Merges overlapping or contiguous half-open intervals [start, end]."""
    valid = [(float(s), float(e)) for s, e in intervals if e > s]
    if not valid:
        return []
    sorted_intervals = sorted(valid, key=lambda x: x[0])
    merged = [sorted_intervals[0]]
    for cur_s, cur_e in sorted_intervals[1:]:
        prev_s, prev_e = merged[-1]
        if cur_s <= prev_e:
            merged[-1] = (prev_s, max(prev_e, cur_e))
        else:
            merged.append((cur_s, cur_e))
    return merged


def infer_config_label(path_str: str) -> str:
    path_lower = path_str.lower()
    has_react = "pure_react" in path_lower
    has_ea = "entity_anchored" in path_lower
    if has_react and has_ea:
        return "ReAct + Entity Anchored"
    elif has_ea:
        return "Entity Anchored"
    elif has_react:
        return "Pure ReAct"
    return "Scheduled"


def format_run_label(path: Path) -> str:
    path_str = str(path)
    path_lower = path_str.lower()
    if "pvsg" in path_lower:
        ds = "PVSG"
    elif "svg2" in path_lower:
        ds = "SVG2"
    else:
        return path.name

    cfg = infer_config_label(path_str)
    run_suffix = ""
    for part in path.parts:
        pl = part.lower()
        if "_run" in pl:
            idx = pl.rfind("_run")
            run_suffix = f" [{part[idx + 1:]}]"
            break
    return f"{ds} ({cfg}){run_suffix}"


def infer_split(video_id: str, path_str: str) -> str:
    path_lower = path_str.lower()
    if "vidor" in path_lower:
        return "VidOR"
    elif "epic_kitchen" in path_lower:
        return "Epic-Kitchens"
    elif "ego4d" in path_lower:
        return "Ego4D"
    elif video_id.startswith("sav_"):
        return "SA-V"
    else:
        return "VSPW"


def analyze_single_trajectory(run_dir: Path) -> dict:
    video_id = run_dir.name
    traj_path = run_dir / "trajectory.json"
    sg_path = run_dir / "scenegraph_raw.json"

    if not traj_path.is_file():
        return None

    try:
        traj_data = json.loads(traj_path.read_text(encoding="utf-8"))
    except Exception:
        return None

    duration = 0.0
    if sg_path.is_file():
        try:
            sg_data = json.loads(sg_path.read_text(encoding="utf-8"))
            duration = float(sg_data.get("meta", {}).get("duration", 0.0))
        except Exception:
            pass

    steps = traj_data.get("steps", traj_data.get("trajectory", []))
    total_steps = len(steps)

    tool_counts = Counter()
    skim_spans = []
    focus_spans = []

    for s in steps:
        act = s.get("action", {})
        fn = act.get("function") or act.get("function_name")
        params = act.get("parameters", {})

        if fn:
            tool_counts[fn] += 1

        if fn in ("skim", "focus"):
            if "start_time" in params and "end_time" in params:
                st = max(0.0, float(params["start_time"]))
                et = float(params["end_time"])
                if et > st:
                    if fn == "skim":
                        skim_spans.append((st, et))
                    else:
                        # Tool execution clamps focus to max 4.0s
                        actual_et = min(et, st + 4.0)
                        focus_spans.append((st, actual_et))

    all_intervals = skim_spans + focus_spans
    merged_all = merge_intervals(all_intervals)
    unique_covered_seconds = sum(e - s for s, e in merged_all)
    gross_seconds_inspected = sum(e - s for s, e in all_intervals)

    if duration <= 0.0 and merged_all:
        duration = max(e for _, e in merged_all)

    coverage_pct = (unique_covered_seconds / duration * 100.0) if duration > 0 else 0.0
    coverage_pct = min(100.0, coverage_pct)

    overlap_seconds = max(0.0, gross_seconds_inspected - unique_covered_seconds)
    gen_overlap_pct = (overlap_seconds / unique_covered_seconds * 100.0) if unique_covered_seconds > 0 else 0.0

    # Macro mean skim span duration per video
    mean_skim_span = (sum(e - s for s, e in skim_spans) / len(skim_spans)) if skim_spans else None

    density = (len(all_intervals) / (duration / 60.0)) if duration > 0 else 0.0

    # Macro tool shares for this specific video
    macro_props = {
        fn: (tool_counts[fn] / total_steps * 100.0) if total_steps > 0 else 0.0
        for fn in ["overview", "skim", "focus", "answer"]
    }

    return {
        "video_id": video_id,
        "split": infer_split(video_id, str(run_dir)),
        "duration": duration,
        "total_steps": total_steps,
        "tool_counts": dict(tool_counts),
        "macro_props": macro_props,
        "coverage_pct": coverage_pct,
        "gen_overlap_pct": gen_overlap_pct,
        "mean_skim_span": mean_skim_span,
        "inspection_density_per_min": density,
    }


def aggregate_results(results: list[dict], name: str) -> dict:
    n = len(results)
    if n == 0:
        return None

    avg_duration = sum(r["duration"] for r in results) / n
    avg_steps = sum(r["total_steps"] for r in results) / n
    avg_coverage = sum(r["coverage_pct"] for r in results) / n
    avg_gen_overlap = sum(r["gen_overlap_pct"] for r in results) / n
    avg_density = sum(r["inspection_density_per_min"] for r in results) / n

    # Tool counts & macro shares
    tool_metrics = {}
    for fn in ["overview", "skim", "focus", "answer"]:
        mean_cnt = sum(r["tool_counts"].get(fn, 0) for r in results) / n
        macro_share = sum(r["macro_props"].get(fn, 0.0) for r in results) / n
        tool_metrics[fn] = {
            "mean_count": round(mean_cnt, 2),
            "macro_share": round(macro_share, 1),
        }

    # Macro mean skim span
    valid_skim_spans = [r["mean_skim_span"] for r in results if r["mean_skim_span"] is not None]
    macro_skim_span = (sum(valid_skim_spans) / len(valid_skim_spans)) if valid_skim_spans else 0.0

    return {
        "name": name,
        "total_videos": n,
        "avg_duration_sec": round(avg_duration, 1),
        "avg_total_steps": round(avg_steps, 2),
        "tools": tool_metrics,
        "avg_coverage_pct": round(avg_coverage, 1),
        "avg_gen_overlap_pct": round(avg_gen_overlap, 1),
        "macro_skim_span_sec": round(macro_skim_span, 1),
        "avg_density_calls_per_min": round(avg_density, 2),
    }


def print_detailed_table(rows: list[dict], title: str = "AGENT EXECUTION & TEMPORAL DIAGNOSTICS"):
    print("\n" + "=" * 126)
    print(title)
    print("=" * 126)
    headers = [
        "Subset / Configuration",
        "Videos",
        "Avg Dur",
        "Calls",
        "Overview (Share%)",
        "Skim Calls (Share%)",
        "Focus Calls (Share%)",
        "Skim Span",
        "Coverage%",
        "Redundancy%",
        "Calls/Min",
    ]
    row_fmt = "{:<38} {:>6} {:>8} {:>6} {:>18} {:>19} {:>20} {:>10} {:>10} {:>12} {:>10}"
    print(row_fmt.format(*headers))
    print("-" * 126)

    for r in rows:
        t = r["tools"]
        overview_str = f"{t['overview']['mean_count']:.1f} ({t['overview']['macro_share']:.0f}%)"
        skim_str = f"{t['skim']['mean_count']:.1f} ({t['skim']['macro_share']:.0f}%)"
        focus_str = f"{t['focus']['mean_count']:.1f} ({t['focus']['macro_share']:.0f}%)"

        print(
            row_fmt.format(
                r["name"][:38],
                r["total_videos"],
                f"{r['avg_duration_sec']:.1f}s",
                f"{r['avg_total_steps']:.1f}",
                overview_str,
                skim_str,
                focus_str,
                f"{r['macro_skim_span_sec']:.1f}s",
                f"{r['avg_coverage_pct']:.1f}%",
                f"{r['avg_gen_overlap_pct']:.1f}%",
                f"{r['avg_density_calls_per_min']:.1f}",
            )
        )
    print("=" * 126 + "\n")


def main():
    parser = argparse.ArgumentParser(description="Analyze agent tool trajectories and temporal coverage.")
    parser.add_argument(
        "--pred_dirs",
        nargs="+",
        required=True,
        help="One or more prediction directories containing trajectory.json files.",
    )
    parser.add_argument("--by_split", action="store_true", help="Breakdown metrics by dataset split (VidOR, Epic-Kitchens, Ego4D, VSPW, SA-V).")
    parser.add_argument("--output_json", default=None, help="Optional output JSON path.")
    args = parser.parse_args()

    overall_rows = []
    split_rows = []

    for d in args.pred_dirs:
        path = Path(d).expanduser().resolve()
        candidate_dirs = [p for p in path.rglob("trajectory.json")]
        video_dirs = sorted(set(p.parent for p in candidate_dirs))

        results = []
        for vdir in video_dirs:
            res = analyze_single_trajectory(vdir)
            if res:
                results.append(res)

        if not results:
            print(f"Warning: No valid trajectories found in {d}")
            continue

        agg_overall = aggregate_results(results, format_run_label(path))
        overall_rows.append(agg_overall)

        if args.by_split:
            splits = sorted(set(r["split"] for r in results))
            for sp in splits:
                sp_res = [r for r in results if r["split"] == sp]
                short_name = "PVSG" if "pvsg" in str(path).lower() else "SVG2"
                config_label = infer_config_label(str(path))
                agg_sp = aggregate_results(sp_res, f"{short_name}-{sp} ({config_label})")
                split_rows.append(agg_sp)

    if split_rows:
        print_detailed_table(split_rows, "SUBSET BREAKDOWN: VidOR, Epic-Kitchens, Ego4D, VSPW, SA-V")
    else:
        print_detailed_table(overall_rows, "OVERALL BENCHMARK EXECUTION & TEMPORAL DIAGNOSTICS")


if __name__ == "__main__":
    main()
