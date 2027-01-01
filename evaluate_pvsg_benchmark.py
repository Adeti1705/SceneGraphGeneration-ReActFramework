#!/usr/bin/env python3
"""
Parallel Multi-Key Benchmark Runner for PVSG Validation (VidOR, Epic Kitchens, Ego4D)
Distributes videos across multiple parallel workers, each using its own API key.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
from pathlib import Path
import subprocess
import sys
import time


from videoseek.interpretability_log import (
    JUDGE_PROMPT_VERSION,
    append_log_errors,
    build_run_info,
    iso_now,
    safe_write_json,
    sanitize_config_for_log,
)
from videoseek.tools.scenegraph_tools import _flatten_object_categories

def parse_args():
    p = argparse.ArgumentParser(
        description="Parallel Multi-Key Benchmark Runner for PVSG Validation Splits"
    )
    p.add_argument(
        "--dataset_root",
        default="./datasets",
        help="Root directory containing vidor/, epic_kitchen/, ego4d/, svg2test/.",
    )
    p.add_argument(
        "--gt_file",
        default="./datasets/PVSG dataset.json",
        help="Path to ground truth PVSG dataset JSON.",
    )
    p.add_argument(
        "--datasets",
        default="vidor,epic_kitchen,ego4d",
        help="Comma-separated datasets to evaluate (vidor,epic_kitchen,ego4d).",
    )
    p.add_argument(
        "--split",
        default="val",
        help="Split name in the GT file's \"split\" table (val, train, dev80, vidor_tune40, ...; 'all' = every video in the folder). Default: val.",
    )
    p.add_argument(
        "--output_dir",
        default="./output/pvsg_val_benchmark",
        help="Output directory.",
    )
    p.add_argument(
        "--model_name",
        default="openai/nvidia/nemotron-3.5-super-vl-120b-a12b",
        help="VLM agent model.",
    )
    p.add_argument(
        "--judge_model_name",
        default="openai/meta/llama-3.3-70b-instruct",
        help="Semantic judge model.",
    )
    p.add_argument(
        "--api_base",
        default="https://integrate.api.nvidia.com/v1",
        help="API base URL for agent.",
    )
    p.add_argument(
        "--judge_api_base",
        default="https://integrate.api.nvidia.com/v1",
        help="API base URL for judge.",
    )
    p.add_argument(
        "--api_keys",
        default=None,
        help="Comma-separated list of API keys (or env NVIDIA_API_KEYS / NVIDIA_API_KEY).",
    )
    p.add_argument(
        "--num_workers",
        type=int,
        default=None,
        help="Number of parallel workers (defaults to number of API keys).",
    )
    p.add_argument(
        "--max_steps",
        type=int,
        default=10,
        help="Max steps per video.",
    )
    p.add_argument(
        "--lenient_semantic",
        action="store_true",
        default=True,
        help="Enable lenient semantic matching with judge.",
    )
    p.add_argument(
        "--no_lenient_semantic",
        action="store_false",
        dest="lenient_semantic",
        help="Disable lenient semantic matching with judge.",
    )
    p.add_argument(
        "--tiou_thresholds",
        default="0.1,0.3,0.5",
        help="Comma-separated tIoU thresholds.",
    )
    p.add_argument(
        "--limit_per_dataset",
        type=int,
        default=None,
        help="Optional limit of videos per dataset (for testing).",
    )
    p.add_argument(
        "--pure_react",
        action="store_true",
        help="Enable pure ReAct agent mode with full tool autonomy.",
    )
    p.add_argument(
        "--entity_anchored",
        action="store_true",
        help="Enable entity-anchored grounding (Hypothesis 1).",
    )
    p.add_argument(
        "--vocab_mode",
        default=None,
        choices=["none", "reference", "closed"],
        help="Vocabulary mode: 'none' (open-vocab), 'reference' (soft reference), or 'closed'. Defaults to 'none' on svg2test and 'reference' on PVSG.",
    )
    p.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose output from evaluate_scenegraph.py.",
    )
    p.add_argument(
        "--no_resume",
        action="store_true",
        help="Force re-running already evaluated videos.",
    )

    # ---- Harness version 5 (docs/HARNESS_V2_PLAN.md, part "Version 5"; docs/HARNESS_RUNBOOK.md)
    p.add_argument("--frame_sampling_factor", type=int, default=1, help="Frame multiplier for overview/skim/focus (Aditi's switch; capped at 8 photos).")
    p.add_argument("--base_v5", action="store_true", help="Version 5 base: Aditi's prompts, no extraction (secretary) call, no time rule, overview 8 photos, direction lines in the answer prompt, honest focus, never-seen-together check.")
    p.add_argument("--overview_frames", type=int, default=None, help="With --base_v5: photos in the overview (default 8; 6 = the old count).")
    p.add_argument("--no_seen_check", action="store_true", help="With --base_v5: turn the never-seen-together check off (ablation).")
    p.add_argument("--focus_check", type=int, default=0, help="S4 (new rules): at most N one-call checks of short (<3 s) action relations after the answer (0 = off).")
    p.add_argument("--frame_select", default="uniform", choices=["uniform", "scout", "scores"], help="How overview/skim pick photos: uniform, scout (change peaks), scores (S7/S8 score files).")
    p.add_argument("--frame_scores_dir", default=None, help="Folder of per-video score files <video_id>.json (for --frame_select scores).")
    p.add_argument("--frame_budget", default="matched", choices=["matched", "adaptive"], help="matched = same photo count as uniform (use this).")
    p.add_argument("--scan_features", default="auto", choices=["auto", "clip", "pixels"], help="Features for the 1 fps scan used by scout.")
    # ---- Version 7 (docs/HARNESS_RUNBOOK.md, part "Version 7")
    p.add_argument("--v7", action="store_true", help="Version 7, the informed agent (videoseek/v7): one call per look sees the frames and decides the next look; code keeps the change map, notebook and budget and builds the graph.")
    p.add_argument("--v7_looks", type=int, default=4, help="Version 7: looks per video, the overview included.")
    p.add_argument("--v7_frame_budget", default="auto", help="Version 7: frames per video (auto = 16 + 0.4 x seconds, 32..72).")
    p.add_argument("--v7_max_frames_per_look", type=int, default=32, help="Version 7: at most this many frames in one call.")
    p.add_argument("--v7_action_cap", type=float, default=None, help="Version 7: limit each side of an action span to this many seconds (default: none, plain half-way to the neighbouring frames).")
    p.add_argument("--video_list", default=None, help="Only these videos: a text file with one video id per line (# starts a comment), e.g. scripts/v7_pilot40.txt.")
    return p.parse_args()


def load_api_keys(cli_keys: str = None) -> list[str]:
    raw_keys = (
        cli_keys
        or os.environ.get("NVIDIA_NIM_API")
        or os.environ.get("NVIDIA_API_KEYS")
        or os.environ.get("NVIDIA_API_KEY")
        or os.environ.get("OPENAI_API_KEY")
    )
    if raw_keys:
        keys = [
            k.strip()
            for k in raw_keys.replace("\n", ",").replace(";", ",").split(",")
            if k.strip()
        ]
        if keys:
            return keys
    raise ValueError(
        "No API keys found! Set NVIDIA_NIM_API='key1,key2,...' in your environment or pass --api_keys."
    )


def find_dataset_videos(
    dataset_root: Path, gt_data: dict, dataset_name: str, split: str
) -> list[tuple[str, Path]]:
    split_dict = gt_data.get("split", {}).get(dataset_name, {})
    if split == "all":
        val_ids = {v for ids in split_dict.values() for v in ids}
    else:
        if split not in split_dict:
            print(f"Warning: split {split!r} not in the GT file for {dataset_name} "
                  f"(it has: {sorted(split_dict)})")
        val_ids = set(split_dict.get(split, []))
    vdir = dataset_root / dataset_name / "videos"
    if not vdir.is_dir():
        print(f"Warning: Directory not found: {vdir}")
        return []

    # Case-insensitive match for .mp4, .MP4, etc.
    all_videos = [p for p in vdir.iterdir() if p.suffix.lower() == ".mp4"]
    matched = [(dataset_name, p) for p in all_videos if p.stem in val_ids]
    return sorted(matched, key=lambda x: x[1].name)


def run_video_job(job_args):
    (
        dataset_name,
        video_path,
        video_idx,
        total_videos,
        api_key,
        key_idx,
        args_dict,
    ) = job_args
    output_dir = Path(args_dict["output_dir"]) / dataset_name
    video_id = video_path.stem
    run_dir = output_dir / video_id
    eval_file = run_dir / "evaluation.json"

    # Resume check
    if not args_dict["no_resume"] and eval_file.is_file():
        try:
            eval_data = json.loads(eval_file.read_text(encoding="utf-8"))
            if eval_data.get("object_strict"):
                print(
                    f"[Worker Key {key_idx+1}] [{dataset_name} {video_idx}/{total_videos}] SKIPPED (already evaluated): {video_path.name}"
                )
                return {
                    "dataset": dataset_name,
                    "video_id": video_id,
                    "status": "CACHED",
                    "evaluation": eval_data,
                    "elapsed": 0.0,
                    "error": None,
                }
        except Exception:
            pass

    key_mask = f"...{api_key[-4:]}" if len(api_key) > 4 else "key"
    print(
        f"[Worker Key {key_idx+1} ({key_mask})] [{dataset_name} {video_idx}/{total_videos}] Starting: {video_path.name}"
    )
    t0 = time.time()

    cmd = [
        sys.executable,
        "-u",
        "evaluate_scenegraph.py",
        "--video_path",
        str(video_path),
        "--gt_file",
        args_dict["gt_file"],
        "--dataset_name",
        dataset_name,
        "--output_dir",
        str(output_dir),
        "--model_name",
        args_dict["model_name"],
        "--judge_model_name",
        args_dict["judge_model_name"],
        "--api_base",
        args_dict["api_base"],
        "--judge_api_base",
        args_dict["judge_api_base"],
        "--api_key",
        api_key,
        "--judge_api_key",
        api_key,
        "--max_steps",
        str(args_dict["max_steps"]),
        "--tiou_thresholds",
        args_dict["tiou_thresholds"],
    ]
    if args_dict.get("lenient_semantic"):
        cmd.append("--lenient_semantic")

    if args_dict.get("pure_react"):
        cmd.append("--pure_react")
    if args_dict.get("entity_anchored"):
        cmd.append("--entity_anchored")
    if args_dict.get("vocab_mode"):
        cmd.extend(["--vocab_mode", args_dict["vocab_mode"]])
    cmd.extend(["--frame_sampling_factor", str(args_dict.get("frame_sampling_factor", 1))])
    for flag in ("base_v5", "no_seen_check"):
        if args_dict.get(flag):
            cmd.append(f"--{flag}")
    if args_dict.get("overview_frames"):
        cmd.extend(["--overview_frames", str(int(args_dict["overview_frames"]))])
    cmd.extend(["--focus_check", str(int(args_dict.get("focus_check") or 0))])
    cmd.extend(["--frame_select", args_dict.get("frame_select") or "uniform"])
    cmd.extend(["--frame_budget", args_dict.get("frame_budget") or "matched"])
    cmd.extend(["--scan_features", args_dict.get("scan_features") or "auto"])
    if args_dict.get("frame_scores_dir"):
        cmd.extend(["--frame_scores_dir", str(args_dict["frame_scores_dir"])])
    if args_dict.get("v7"):
        cmd.append("--v7")
        cmd.extend(["--v7_looks", str(int(args_dict.get("v7_looks") or 4))])
        cmd.extend(["--v7_frame_budget", str(args_dict.get("v7_frame_budget") or "auto")])
        cmd.extend(["--v7_max_frames_per_look", str(int(args_dict.get("v7_max_frames_per_look") or 32))])
        if args_dict.get("v7_action_cap"):
            cmd.extend(["--v7_action_cap", str(float(args_dict["v7_action_cap"]))])
    if args_dict.get("verbose"):
        cmd.append("--verbose")

    run_dir.mkdir(parents=True, exist_ok=True)
    log_file = run_dir / "eval_run.log"

    try:
        with log_file.open("w", encoding="utf-8") as lf:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            for line in proc.stdout:
                lf.write(line)
                lf.flush()
                if line.startswith("[STEP ") and "ACTIONS" in line:
                    step_num = line.split("]")[0].replace("[STEP", "").split("/")[0].strip()
                    print(
                        f"[Worker Key {key_idx+1}] [{dataset_name} {video_idx}/{total_videos}] {video_id} -> Step {step_num}/10"
                    )
            proc.wait()
            retcode = proc.returncode

        elapsed = time.time() - t0

        if retcode != 0:
            err_msg = f"Process exited with code {retcode}. See {log_file}"
            print(
                f"[Worker Key {key_idx+1}] [{dataset_name} {video_idx}/{total_videos}] FAILED ({elapsed:.1f}s): {err_msg}"
            )
            return {
                "dataset": dataset_name,
                "video_id": video_id,
                "status": "FAILED",
                "evaluation": None,
                "elapsed": elapsed,
                "error": err_msg,
            }

        eval_data = None
        if eval_file.is_file():
            eval_data = json.loads(eval_file.read_text(encoding="utf-8"))

        r05 = 0.0
        if eval_data:
            r05 = eval_data.get("0.5", {}).get("recall", 0.0) * 100
        print(
            f"[Worker Key {key_idx+1}] [{dataset_name} {video_idx}/{total_videos}] DONE in {elapsed:.1f}s | Rel tIoU>=0.5 Recall: {r05:.1f}%"
        )
        return {
            "dataset": dataset_name,
            "video_id": video_id,
            "status": "SUCCESS",
            "evaluation": eval_data,
            "elapsed": elapsed,
            "error": None,
        }
    except Exception as e:
        elapsed = time.time() - t0
        print(
            f"[Worker Key {key_idx+1}] [{dataset_name} {video_idx}/{total_videos}] EXCEPTION: {e}"
        )
        return {
            "dataset": dataset_name,
            "video_id": video_id,
            "status": "ERROR",
            "evaluation": None,
            "elapsed": elapsed,
            "error": str(e),
        }


def aggregate_dataset_metrics(results: list, tiou_thresholds: list) -> dict:
    total = len(results)
    successful = [r for r in results if r.get("evaluation")]
    if total == 0:
        return {
            "count": 0,
            "successful_count": 0,
            "crashed_count": 0,
            "lenient_complete": False,
            "lenient_judged_count": 0,
            "lenient_expected_count": 0,
        }
    judged_obj = [r for r in successful if isinstance(r["evaluation"].get("object_lenient"), dict)]
    lenient_complete = bool(successful) and (len(judged_obj) == len(successful))
    res = {
        "count": total,
        "successful_count": len(successful),
        "crashed_count": total - len(successful),
        "lenient_complete": lenient_complete,
        "lenient_judged_count": len(judged_obj),
        "lenient_expected_count": len(successful),
        "object_strict": {
            "precision": sum(
                r["evaluation"].get("object_strict", {}).get("precision", 0.0)
                for r in successful
            )
            / total,
            "recall": sum(
                r["evaluation"].get("object_strict", {}).get("recall", 0.0)
                for r in successful
            )
            / total,
        },
        "relations_strict": {},
        "object_lenient": {
            "precision": (
                sum(r["evaluation"]["object_lenient"]["precision"] for r in judged_obj) / total
                if lenient_complete
                else None
            ),
            "recall": (
                sum(r["evaluation"]["object_lenient"]["recall"] for r in judged_obj) / total
                if lenient_complete
                else None
            ),
        },
        "relations_lenient": {},
    }
    for t in tiou_thresholds:
        t_str = f"{t:.1f}" if isinstance(t, float) else str(t)
        res["relations_strict"][t_str] = {
            "precision": sum(
                (r["evaluation"].get(t_str) or r["evaluation"].get(str(t)) or {}).get("precision", 0.0)
                for r in successful
            )
            / total,
            "recall": sum(
                (r["evaluation"].get(t_str) or r["evaluation"].get(str(t)) or {}).get("recall", 0.0)
                for r in successful
            )
            / total,
        }
        lenient_entries = [
            ((r["evaluation"].get("lenient") or {}).get(t_str) or (r["evaluation"].get("lenient") or {}).get(str(t)))
            for r in successful
        ]
        valid_lenient = [e for e in lenient_entries if isinstance(e, dict)]
        t_lenient_ok = lenient_complete and (len(valid_lenient) == len(successful))
        res["relations_lenient"][t_str] = {
            "precision": (
                sum(e.get("precision", 0.0) for e in valid_lenient) / total
                if t_lenient_ok
                else None
            ),
            "recall": (
                sum(e.get("recall", 0.0) for e in valid_lenient) / total
                if t_lenient_ok
                else None
            ),
        }
    return res


def prevent_mac_sleep():
    """Prevents system and display sleep on macOS while this process runs."""
    if sys.platform == "darwin":
        try:
            pid = os.getpid()
            subprocess.Popen(
                ["caffeinate", "-d", "-i", "-m", "-u", "-w", str(pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            print("[System] macOS caffeinate active: sleep is automatically disabled.")
        except Exception:
            pass


def main():
    prevent_mac_sleep()
    args = parse_args()
    api_keys = load_api_keys(args.api_keys)
    num_workers = args.num_workers or len(api_keys)
    print(
        f"Loaded {len(api_keys)} API key(s). Running with {num_workers} parallel worker(s)."
    )

    gt_path = Path(args.gt_file).expanduser().resolve()
    if not gt_path.is_file():
        raise FileNotFoundError(f"GT file not found: {gt_path}")
    gt_data = json.loads(gt_path.read_text(encoding="utf-8"))

    target_datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
    dataset_root = Path(args.dataset_root).expanduser().resolve()

    jobs = []
    video_plan = {}
    for ds in target_datasets:
        vids = find_dataset_videos(dataset_root, gt_data, ds, args.split)
        if args.video_list:
            keep_ids = {x.strip() for x in Path(args.video_list).read_text().splitlines() if x.strip() and not x.strip().startswith("#")}
            vids = [v for v in vids if v[1].stem in keep_ids]
        if args.limit_per_dataset:
            vids = vids[: args.limit_per_dataset]
        video_plan[ds] = vids
        print(f"Dataset '{ds}' ({args.split}): found {len(vids)} video(s)")

    total_all_videos = sum(len(vids) for vids in video_plan.values())
    print(
        f"\nTOTAL VIDEOS TO EVALUATE: {total_all_videos} across {len(target_datasets)} dataset(s)"
    )

    if total_all_videos == 0:
        print("No videos to evaluate. Exiting.")
        return

    if args.frame_select == "scores":
        # every video needs its score file (S7 or S8), else the run would silently use even photos
        if not args.frame_scores_dir:
            raise SystemExit("--frame_select scores needs --frame_scores_dir <folder of <video_id>.json>")
        sdir = Path(args.frame_scores_dir).expanduser().resolve()
        missing = [p.stem for vids in video_plan.values() for _, p in vids if not (sdir / f"{p.stem}.json").is_file()]
        if missing:
            raise SystemExit(f"{len(missing)} of {total_all_videos} videos have no score file in {sdir} "
                             f"(first: {missing[:5]}). Make them first (s8_frame_scorer/export_scores.py).")
        args.frame_scores_dir = str(sdir)

    output_dir = Path(args.output_dir).expanduser().resolve()
    saved = output_dir / "config_used.json"
    if saved.is_file() and not args.no_resume:
        # never mix version 7 and another agent in one folder (finished videos are skipped on resume)
        if bool(json.loads(saved.read_text(encoding="utf-8")).get("v7")) != bool(args.v7):
            raise SystemExit(f"{output_dir} holds a run of the other agent (--v7 differs). Use a separate --output_dir.")
    output_dir.mkdir(parents=True, exist_ok=True)

    args_dict = vars(args)
    job_index = 0
    all_job_specs = []
    for ds, vids in video_plan.items():
        for idx, (dname, vpath) in enumerate(vids, start=1):
            assigned_key_idx = job_index % len(api_keys)
            assigned_key = api_keys[assigned_key_idx]
            spec = (
                dname,
                vpath,
                idx,
                len(vids),
                assigned_key,
                assigned_key_idx,
                args_dict,
            )
            all_job_specs.append(spec)
            job_index += 1

    t_start = time.time()
    created_at = iso_now()
    agent_mode = (
        "entity_anchored"
        if args.entity_anchored
        else ("pure_react" if args.pure_react else "controlled")
    )
    dataset_label = "svg2test" if target_datasets == ["svg2test"] else "pvsg"
    raw_vocab_objs = gt_data.get("objects", {})
    has_closed_tax = isinstance(raw_vocab_objs, dict) and ("thing" in raw_vocab_objs or "stuff" in raw_vocab_objs)
    resolved_vocab_mode = args.vocab_mode or ("none" if (dataset_label == "svg2test" or not has_closed_tax) else "reference")
    if resolved_vocab_mode != "none" and (dataset_label == "svg2test" or not has_closed_tax):
        raise ValueError(
            f"--vocab_mode={resolved_vocab_mode!r} cannot use test-set labels from {gt_path.name}. "
            "Use --vocab_mode none for open-vocabulary benchmarks like svg2test."
        )
    vocab_objs = [] if resolved_vocab_mode == "none" else _flatten_object_categories(raw_vocab_objs)
    vocab_preds = [] if resolved_vocab_mode == "none" else list(gt_data.get("relations", []) or [])
    all_video_ids = [vpath.stem for _, vids in video_plan.items() for _, vpath in vids]
    run_settings = {
        "max_steps": args.max_steps,
        "scenegraph_focus_max_seconds": 4.0,
        "frame_sampling_factor": args.frame_sampling_factor,
        "base_v5": bool(args.base_v5),
        "seen_check": bool(args.base_v5 and not args.no_seen_check),
        "honest_focus": bool(args.base_v5),
        "overview_num_frames": (args.overview_frames or 8) if args.base_v5 else None,
        "focus_check": int(args.focus_check or 0),
        "frame_select": args.frame_select,
        "frame_scores_dir": args.frame_scores_dir,
        "frame_budget": args.frame_budget,
        "scan_features": args.scan_features,
        "system_prompt_file_present": (Path(__file__).resolve().parent / "config" / "prompts_scenegraph.yaml").is_file(),
        "tiou_thresholds": args.tiou_thresholds,
        "lenient_semantic": bool(args.lenient_semantic),
        "pure_react": bool(args.pure_react),
        "entity_anchored": bool(args.entity_anchored),
        "vocab_mode": resolved_vocab_mode,
        "log_reply_triplets": not bool(args.base_v5),
        "num_workers": num_workers,
        "limit_per_dataset": args.limit_per_dataset,
        "video_list": args.video_list,
        "v7": bool(args.v7),
        "v7_looks": int(args.v7_looks) if args.v7 else None,
        "v7_frame_budget": args.v7_frame_budget if args.v7 else None,
        "v7_max_frames_per_look": int(args.v7_max_frames_per_look) if args.v7 else None,
        "v7_action_cap": args.v7_action_cap if args.v7 else None,
    }
    initial_counts = {
        "videos_total": total_all_videos,
        "answered": 0,
        "forced_answer": 0,
        "crashed": 0,
        "skipped": 0,
    }
    run_log_errors = []
    run_info = build_run_info(
        run_name=output_dir.name,
        created_at=created_at,
        finished_at=None,
        agent_mode=agent_mode,
        dataset=dataset_label,
        split=args.split,
        video_ids=all_video_ids,
        model_name=args.model_name,
        api_base=args.api_base,
        judge_model_name=args.judge_model_name,
        judge_api_base=args.judge_api_base,
        lenient_enabled=bool(args.lenient_semantic),
        vocab_objects=vocab_objs,
        vocab_predicates=vocab_preds,
        settings=run_settings,
        counts=initial_counts,
        vocab_mode=resolved_vocab_mode,
    )
    safe_write_json(output_dir / "run_info.json", run_info, log_errors=run_log_errors)
    safe_write_json(output_dir / "config_used.json", sanitize_config_for_log({**vars(args), **run_settings}), log_errors=run_log_errors)
    append_log_errors(output_dir, run_log_errors)

    results = []
    print(f"\n========================================")
    print(f"LAUNCHING PARALLEL PVSG BENCHMARK")
    print(f"Agent Model: {args.model_name}")
    print(f"Judge Model: {args.judge_model_name}")
    print(f"Workers: {num_workers} | API Keys: {len(api_keys)}")
    print(f"========================================\n")

    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        futures = {
            executor.submit(run_video_job, spec): spec for spec in all_job_specs
        }
        for future in as_completed(futures):
            res = future.result()
            results.append(res)

    total_elapsed = time.time() - t_start
    # Update run_info.json with final counts and finished_at
    try:
        answered_cnt = 0
        forced_cnt = 0
        crashed_cnt = 0
        skipped_cnt = 0
        for r in results:
            st = r.get("status")
            if st == "CACHED":
                skipped_cnt += 1
            elif st == "SUCCESS":
                vinfo_path = output_dir / r["dataset"] / r["video_id"] / "video_info.json"
                fr = "answered"
                if vinfo_path.is_file():
                    try:
                        fr = json.loads(vinfo_path.read_text(encoding="utf-8")).get("finish_reason", "answered")
                    except Exception:
                        pass
                if fr == "forced_answer_last_step":
                    forced_cnt += 1
                else:
                    answered_cnt += 1
            else:
                crashed_cnt += 1
        run_info["finished_at"] = iso_now()
        run_info["counts"] = {
            "videos_total": total_all_videos,
            "answered": answered_cnt,
            "forced_answer": forced_cnt,
            "crashed": crashed_cnt,
            "skipped": skipped_cnt,
        }
        safe_write_json(output_dir / "run_info.json", run_info, log_errors=run_log_errors)
        if run_log_errors:
            append_log_errors(output_dir, run_log_errors)
    except Exception as exc:
        append_log_errors(output_dir, [{"video": None, "step": None, "message": f"run_info update failed: {exc}"}])
    tiou_thresholds = [
        float(x.strip()) for x in args.tiou_thresholds.split(",") if x.strip()
    ]

    # Per dataset summaries
    dataset_summaries = {}
    for ds in target_datasets:
        ds_results = [r for r in results if r["dataset"] == ds]
        dataset_summaries[ds] = aggregate_dataset_metrics(
            ds_results, tiou_thresholds
        )

    # Global overall summary
    overall_summary = aggregate_dataset_metrics(results, tiou_thresholds)
    overall_summary["total_elapsed_seconds"] = total_elapsed
    overall_summary["datasets"] = dataset_summaries
    overall_summary["agent_model"] = args.model_name
    overall_summary["judge_model"] = args.judge_model_name if args.lenient_semantic else None
    if not args.lenient_semantic:
        overall_summary["judge_note"] = "no judging in this run; see batch_summary.json / metrics_report.json after score_parallel.py"

    summary_file = output_dir / "pvsg_benchmark_summary.json"
    summary_file.write_text(
        json.dumps(overall_summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    # Also write a dataset-specific summary name if running on svg2test or custom benchmark
    ds_summary_name = f"{'_'.join(target_datasets)}_benchmark_summary.json"
    (output_dir / ds_summary_name).write_text(
        json.dumps(overall_summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    # Print Report
    print(f"\n========================================================")
    print(
        f"PVSG VALIDATION BENCHMARK RESULTS ({overall_summary.get('successful_count', 0)}/{total_all_videos} succeeded in {total_elapsed/60:.1f}m; crashed=0.0)"
    )
    print(f"========================================================")
    for ds in target_datasets:
        d_metrics = dataset_summaries.get(ds, {})
        cnt = d_metrics.get("count", 0)
        succ_cnt = d_metrics.get("successful_count", 0)
        if cnt == 0:
            print(f"\n[{ds.upper()}] No videos evaluated.")
            continue
        def _fmt_pct(val):
            return "n/a" if val is None else f"{val * 100:.2f}%"

        obj_p = d_metrics["object_strict"]["precision"] * 100
        obj_r = d_metrics["object_strict"]["recall"] * 100
        l_obj_r_str = _fmt_pct((d_metrics.get("object_lenient") or {}).get("recall"))
        print(f"\n[{ds.upper()}] ({succ_cnt}/{cnt} succeeded)")
        print(
            f"  Object Match: Strict Recall={obj_r:.2f}%, Lenient Recall={l_obj_r_str} (Precision={obj_p:.2f}%)"
        )
        for t in tiou_thresholds:
            t_str = f"{t:.1f}" if isinstance(t, float) else str(t)
            s_r = d_metrics["relations_strict"].get(t_str, {}).get("recall", 0.0) * 100
            l_r_str = _fmt_pct((d_metrics.get("relations_lenient") or {}).get(t_str, {}).get("recall"))
            print(
                f"  Rel tIoU>={t}: Strict Recall={s_r:.2f}%, Lenient Recall={l_r_str}"
            )

        if not d_metrics.get("lenient_complete"):
            print(
                f"  lenient: n/a (judged {d_metrics.get('lenient_judged_count', 0)} of {d_metrics.get('lenient_expected_count', 0)} videos)"
            )

    def _fmt_pct_all(val):
        return "n/a" if val is None else f"{val * 100:.2f}%"

    print(f"\n[OVERALL MACRO PVSG BENCHMARK]")
    all_obj_r = overall_summary.get("object_strict", {}).get("recall", 0.0) * 100
    all_l_obj_r_str = _fmt_pct_all((overall_summary.get("object_lenient") or {}).get("recall"))
    print(
        f"  Object Match: Strict Recall={all_obj_r:.2f}%, Lenient Recall={all_l_obj_r_str}"
    )
    for t in tiou_thresholds:
        t_str = f"{t:.1f}" if isinstance(t, float) else str(t)
        s_r = overall_summary.get("relations_strict", {}).get(t_str, {}).get("recall", 0.0) * 100
        l_r_str = _fmt_pct_all((overall_summary.get("relations_lenient") or {}).get(t_str, {}).get("recall"))
        print(
            f"  Rel tIoU>={t}: Strict Recall={s_r:.2f}%, Lenient Recall={l_r_str}"
        )
    if not overall_summary.get("lenient_complete"):
        print(
            f"  lenient: n/a (judged {overall_summary.get('lenient_judged_count', 0)} of {overall_summary.get('lenient_expected_count', 0)} videos)"
        )
    print(f"========================================================")
    print(f"Full benchmark results saved to: {summary_file}")


if __name__ == "__main__":
    main()

