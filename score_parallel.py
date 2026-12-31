#!/usr/bin/env python3
"""
Parallel Multi-Key Scorer for Video Scene Graph Predictions.
Distributes saved predictions across parallel worker processes,
each authenticated with its own API key, and safely merges semantic cache.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
from pathlib import Path
import sys
import time
from collections import Counter

from config import general_config
from evaluate_scenegraph import (
    select_ground_truth,
    build_semantic_alignment,
    evaluate_scene_graph,
    build_relation_diagnostics,
    resolve_judge_api_base,
    resolve_judge_api_key,
)


def parse_args():
    p = argparse.ArgumentParser(
        description="Parallel Multi-Key Scorer for PVSG Predictions"
    )
    p.add_argument(
        "--pred_dir",
        required=True,
        help="Directory containing video subdirectories (or a dataset parent directory).",
    )
    p.add_argument(
        "--gt_file",
        default="./svg2_dataset/PVSG dataset.json",
        help="Path to ground truth PVSG dataset JSON.",
    )
    p.add_argument(
        "--dataset_name",
        default=None,
        help="Dataset name (vidor, epic_kitchen, ego4d). If omitted, inferred from path.",
    )
    p.add_argument(
        "--output_dir",
        default=None,
        help="Output directory for cache and summary (defaults to --pred_dir).",
    )
    p.add_argument(
        "--judge_model_name",
        default="openai/meta/llama-3.3-70b-instruct",
        help="Judge model name for pairwise semantic matching.",
    )
    p.add_argument(
        "--judge_api_base",
        default="https://integrate.api.nvidia.com/v1",
        help="Optional API base URL for judge model.",
    )
    p.add_argument(
        "--api_keys",
        default=None,
        help="Comma-separated list of API keys (or env GROQ_API_KEYS / NVIDIA_API_KEYS / etc.).",
    )
    p.add_argument(
        "--num_workers",
        type=int,
        default=None,
        help="Number of parallel workers (defaults to number of API keys).",
    )
    p.add_argument(
        "--tiou_thresholds",
        default="0.1,0.3,0.5",
        help="Comma-separated tIoU thresholds for evaluation.",
    )
    p.add_argument(
        "--no_resume",
        action="store_true",
        help="Force re-scoring videos that already have lenient evaluation.",
    )
    p.add_argument(
        "--verbose",
        action="store_true",
        help="Print verbose step logs.",
    )
    return p.parse_args()


def load_api_keys(cli_keys: str, model_name: str) -> list[str]:
    raw_keys = None
    if cli_keys:
        raw_keys = cli_keys
    elif "groq" in model_name.lower():
        raw_keys = (
            os.environ.get("GROQ_API_KEYS")
            or os.environ.get("GROQ_API_KEY")
        )
    else:
        raw_keys = (
            os.environ.get("NVIDIA_API_KEYS")
            or os.environ.get("NVIDIA_API_KEY")
            or os.environ.get("NVIDIA_NIM_API")
            or os.environ.get("OPENAI_API_KEY")
        )

    if not raw_keys:
        # Check all possible fallbacks
        raw_keys = (
            os.environ.get("GROQ_API_KEYS")
            or os.environ.get("GROQ_API_KEY")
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
        "No API keys found! Pass --api_keys 'key1,key2,...' or export GROQ_API_KEYS / NVIDIA_API_KEYS."
    )


_RUN_MARKERS = ("scenegraph_raw.json", "error.txt", "eval_run.log", "trajectory.json", "answer_raw.txt", "video_info.json")


def _is_video_dir(p: Path) -> bool:
    return p.is_dir() and any((p / m).is_file() for m in _RUN_MARKERS)


def collect_target_runs(pred_path: Path, target_dataset: str = None) -> list[tuple[str, Path]]:
    """Finds all video run directories (including crashed ones without scenegraph_raw.json),
    matching the discovery rule in report_metrics.py."""
    targets = []
    subdirs = [p for p in pred_path.iterdir() if p.is_dir()]
    has_video_dirs_here = any(_is_video_dir(p) for p in subdirs)

    if has_video_dirs_here:
        dname = target_dataset or pred_path.name
        for p in subdirs:
            if _is_video_dir(p):
                targets.append((dname, p))
    else:
        # Check for nested dataset directories (vidor, epic_kitchen, ego4d, svg2test)
        for ds_dir in subdirs:
            dname = ds_dir.name
            if target_dataset and dname != target_dataset:
                continue
            for vdir in ds_dir.iterdir():
                if _is_video_dir(vdir):
                    targets.append((dname, vdir))

    return sorted(targets, key=lambda x: (x[0], x[1].name))


def score_single_video_job(job_args):
    (
        dataset_name,
        run_dir,
        video_idx,
        total_videos,
        api_key,
        key_idx,
        args_dict,
        gt_data,
        object_categories,
        predicates,
        worker_cache_path,
    ) = job_args

    video_id = run_dir.name
    eval_file = run_dir / "evaluation.json"
    align_file = run_dir / "semantic_alignment.json"

    # Resume check (only skip if lenient alignment actually succeeded, not null)
    if not args_dict["no_resume"] and eval_file.is_file():
        try:
            existing = json.loads(eval_file.read_text(encoding="utf-8"))
            if isinstance(existing.get("object_lenient"), dict):
                return {
                    "dataset": dataset_name,
                    "video_id": video_id,
                    "status": "SKIPPED",
                    "evaluation": existing,
                }
        except Exception:
            pass

    key_mask = f"...{api_key[-4:]}" if len(api_key) > 4 else "key"
    tiou_thresholds = tuple(
        float(x.strip()) for x in args_dict["tiou_thresholds"].split(",") if x.strip()
    )

    raw_path = run_dir / "scenegraph_raw.json"
    if not raw_path.is_file():
        return {
            "dataset": dataset_name,
            "video_id": video_id,
            "status": "MISSING_RAW",
            "evaluation": None,
        }

    try:
        gt_record = select_ground_truth(gt_data, video_id)
    except Exception as e:
        return {
            "dataset": dataset_name,
            "video_id": video_id,
            "status": "GT_ERROR",
            "error": str(e),
            "evaluation": None,
        }

    pred_graph = json.loads(raw_path.read_text(encoding="utf-8"))

    judge_api_base = resolve_judge_api_base(
        args_dict["judge_model_name"], args_dict.get("judge_api_base")
    )
    judge_config = dict(general_config)
    judge_config.update({
        "model_name": args_dict["judge_model_name"],
        "api_base": judge_api_base,
        "api_key": api_key,
        "api_version": None,
        "seed": 42,
        "temperature": 0,
        "scenegraph_object_categories": object_categories,
        "scenegraph_predicates": predicates,
    })

    # Semantic alignment
    semantic_alignment = None
    if align_file.is_file():
        try:
            align_data = json.loads(align_file.read_text(encoding="utf-8"))
            semantic_alignment = {
                (row["element_type"], row["ground_truth"], row["prediction"]): row["class"]
                for row in align_data
            }
        except Exception:
            semantic_alignment = None

    if semantic_alignment is None:
        try:
            semantic_alignment = build_semantic_alignment(
                pred_graph,
                gt_record,
                judge_config,
                cache_path=worker_cache_path,
            )
            align_file.write_text(
                json.dumps(
                    [
                        {
                            "element_type": element_type,
                            "ground_truth": ground_truth_label,
                            "prediction": predicted_label,
                            "class": alignment,
                        }
                        for (element_type, ground_truth_label, predicted_label), alignment
                        in sorted(semantic_alignment.items())
                    ],
                    indent=2,
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
        except Exception as e:
            if args_dict.get("verbose"):
                print(f"[Worker Key {key_idx+1}] Warning: alignment failed for {video_id} ({e})")
            semantic_alignment = None

    # Compute evaluation metrics
    evaluation = evaluate_scene_graph(
        pred_graph,
        gt_record,
        tiou_thresholds=tiou_thresholds,
        semantic_alignment=semantic_alignment,
        judge_model_name=args_dict.get("judge_model_name") if semantic_alignment is not None else None,
    )
    eval_file.write_text(
        json.dumps(evaluation, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (run_dir / "relation_diagnostics.json").write_text(
        json.dumps(
            build_relation_diagnostics(pred_graph, gt_record, tiou_thresholds),
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    # Log summary of results
    s_obj = evaluation.get("object_strict", {}).get("recall", 0.0) * 100
    if evaluation.get("object_lenient") is None or evaluation.get("lenient") is None:
        print(f"{video_id}: strict evaluation saved; lenient judge unavailable, retry on resume")
        return {"dataset": dataset_name, "video_id": video_id, "status": "UNJUDGED",
                "evaluation": evaluation}
    l_obj = evaluation["object_lenient"].get("recall", 0.0) * 100
    s_rel = evaluation.get("0.1", {}).get("recall", 0.0) * 100
    l_rel = evaluation.get("lenient", {}).get("0.1", {}).get("recall", 0.0) * 100

    print(
        f"[Worker Key {key_idx+1} ({key_mask})] [{dataset_name} {video_idx}/{total_videos}] "
        f"{video_id} -> Obj Rec: {s_obj:.1f}% -> {l_obj:.1f}% | Rel@0.1 Rec: {s_rel:.1f}% -> {l_rel:.1f}%"
    )

    return {
        "dataset": dataset_name,
        "video_id": video_id,
        "status": "SUCCESS",
        "evaluation": evaluation,
    }


def merge_worker_caches(output_dir: Path, num_workers: int):
    """Merges all worker cache files into the master semantic_alignment_cache.json."""
    master_cache_path = output_dir / "semantic_alignment_cache.json"
    unified = {}
    if master_cache_path.is_file():
        try:
            for row in json.loads(master_cache_path.read_text(encoding="utf-8")):
                unified[(row["element_type"], row["ground_truth"], row["prediction"])] = row["class"]
        except Exception:
            pass

    for worker_idx in range(num_workers):
        w_cache_path = output_dir / f".cache_worker_{worker_idx}.json"
        if w_cache_path.is_file():
            try:
                for row in json.loads(w_cache_path.read_text(encoding="utf-8")):
                    unified[(row["element_type"], row["ground_truth"], row["prediction"])] = row["class"]
                w_cache_path.unlink()  # clean up temp worker cache
            except Exception:
                pass

    master_cache_path.write_text(
        json.dumps(
            [
                {"element_type": k[0], "ground_truth": k[1], "prediction": k[2], "class": v}
                for k, v in sorted(unified.items())
            ],
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"\n[Cache] Unified {len(unified)} semantic pairs into: {master_cache_path}")


def main():
    args = parse_args()
    pred_path = Path(args.pred_dir).expanduser().resolve()
    if not pred_path.is_dir():
        raise FileNotFoundError(f"Prediction directory not found: {pred_path}")

    output_dir = Path(args.output_dir or args.pred_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    api_keys = load_api_keys(args.api_keys, args.judge_model_name)
    num_workers = args.num_workers or len(api_keys)

    print("========================================================")
    print("PARALLEL MULTI-KEY SCENE GRAPH SCORER")
    print(f"Prediction Dir : {pred_path}")
    print(f"Judge Model    : {args.judge_model_name}")
    print(f"Workers / Keys : {num_workers} workers | {len(api_keys)} API keys")
    print("========================================================\n")

    gt_path = Path(args.gt_file).expanduser().resolve()
    if not gt_path.is_file():
        raise FileNotFoundError(f"GT file not found: {gt_path}")
    gt_data = json.loads(gt_path.read_text(encoding="utf-8"))

    object_categories = gt_data.get("objects", {})
    predicates = gt_data.get("relations", [])

    targets = collect_target_runs(pred_path, args.dataset_name)
    print(f"Found {len(targets)} video prediction run(s) to score.")

    if not targets:
        print("No predictions found to score. Exiting.")
        return

    # Seed worker caches from existing master cache if available
    master_cache_path = output_dir / "semantic_alignment_cache.json"
    master_cache_data = "[]"
    if master_cache_path.is_file():
        master_cache_data = master_cache_path.read_text(encoding="utf-8")

    job_specs = []
    args_dict = vars(args)
    for idx, (dname, run_dir) in enumerate(targets, start=1):
        key_idx = (idx - 1) % len(api_keys)
        assigned_key = api_keys[key_idx]
        worker_cache = output_dir / f".cache_worker_{key_idx}.json"
        if not worker_cache.is_file() and master_cache_data:
            worker_cache.write_text(master_cache_data, encoding="utf-8")

        spec = (
            dname,
            run_dir,
            idx,
            len(targets),
            assigned_key,
            key_idx,
            args_dict,
            gt_data,
            object_categories,
            predicates,
            worker_cache,
        )
        job_specs.append(spec)

    t0 = time.time()
    results = []
    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        futures = {executor.submit(score_single_video_job, spec): spec for spec in job_specs}
        for future in as_completed(futures):
            res = future.result()
            results.append(res)

    elapsed = time.time() - t0
    merge_worker_caches(output_dir, len(api_keys))

    # Summary table (crashed/failed videos count as 0.0, matching report_metrics.py)
    successful = [r for r in results if r.get("evaluation")]
    n_ok = len(successful)
    total = len(targets)
    tiou_thresholds = [float(x.strip()) for x in args.tiou_thresholds.split(",") if x.strip()]

    print("\n========================================================")
    print(f"BENCHMARK SCORING COMPLETED ({n_ok}/{total} succeeded in {elapsed/60:.1f}m; crashed=0.0)")
    print("========================================================")

    def _fmt_pct(val):
        return "n/a" if val is None else f"{val * 100:.2f}%"

    if total > 0:
        strict_obj_p = sum(r["evaluation"].get("object_strict", {}).get("precision", 0.0) for r in successful) / total
        strict_obj_r = sum(r["evaluation"].get("object_strict", {}).get("recall", 0.0) for r in successful) / total
        judged_obj = [r for r in successful if isinstance(r["evaluation"].get("object_lenient"), dict)]
        lenient_complete = bool(successful) and (len(judged_obj) == len(successful))
        lenient_obj_p = (
            sum(r["evaluation"]["object_lenient"]["precision"] for r in judged_obj) / total
            if lenient_complete else None
        )
        lenient_obj_r = (
            sum(r["evaluation"]["object_lenient"]["recall"] for r in judged_obj) / total
            if lenient_complete else None
        )

        print(f"Object Strict : Prec = {_fmt_pct(strict_obj_p)} | Rec = {_fmt_pct(strict_obj_r)}")
        print(f"Object Lenient: Prec = {_fmt_pct(lenient_obj_p)} | Rec = {_fmt_pct(lenient_obj_r)}")
        print("-" * 56)

        relations_strict = {}
        relations_lenient = {}

        for t in tiou_thresholds:
            t_str = f"{t:.1f}"
            s_p = sum(((r["evaluation"].get(t) or r["evaluation"].get(t_str) or r["evaluation"].get(str(t)) or {}).get("precision", 0.0)) for r in successful) / total
            s_r = sum(((r["evaluation"].get(t) or r["evaluation"].get(t_str) or r["evaluation"].get(str(t)) or {}).get("recall", 0.0)) for r in successful) / total

            valid_l = [
                ((r["evaluation"].get("lenient") or {}).get(t) or (r["evaluation"].get("lenient") or {}).get(t_str) or (r["evaluation"].get("lenient") or {}).get(str(t)))
                for r in successful
            ]
            valid_l = [e for e in valid_l if isinstance(e, dict)]
            t_lenient_ok = lenient_complete and (len(valid_l) == len(successful))
            l_p = (sum(e.get("precision", 0.0) for e in valid_l) / total) if t_lenient_ok else None
            l_r = (sum(e.get("recall", 0.0) for e in valid_l) / total) if t_lenient_ok else None

            relations_strict[t_str] = {"precision": s_p, "recall": s_r}
            relations_lenient[t_str] = {"precision": l_p, "recall": l_r}

            print(f"tIoU >= {t_str} Strict : Prec = {_fmt_pct(s_p)} | Rec = {_fmt_pct(s_r)}")
            print(f"tIoU >= {t_str} Lenient: Prec = {_fmt_pct(l_p)} | Rec = {_fmt_pct(l_r)}")
            print("-" * 56)

        if not lenient_complete:
            print(f"lenient: n/a (judged {len(judged_obj)} of {len(successful)} videos)")

        summary_file = output_dir / "batch_summary.json"
        summary_file.write_text(
            json.dumps(
                {
                    "total_videos": total,
                    "successful_evaluations": n_ok,
                    "crashed_videos": total - n_ok,
                    "lenient_complete": lenient_complete,
                    "lenient_judged_count": len(judged_obj),
                    "lenient_expected_count": len(successful),
                    "judge_model": args.judge_model_name,
                    "elapsed_seconds": elapsed,
                    "object_strict": {"precision": strict_obj_p, "recall": strict_obj_r},
                    "object_lenient": {"precision": lenient_obj_p, "recall": lenient_obj_r},
                    "relations_strict": relations_strict,
                    "relations_lenient": relations_lenient,
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        print(f"Summary saved to: {summary_file}")


if __name__ == "__main__":
    main()

