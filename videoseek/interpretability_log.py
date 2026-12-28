"""
Crash-proof interpretability logging helpers for VideoSeek Scene Graph Generation.
All writers wrap in try/except and append failures to log_errors.json so logging
can never crash a benchmark run.
"""

from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
from typing import Any, Dict, List, Optional

JUDGE_PROMPT_VERSION = "v1"


def iso_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def safe_write_json(path: Path, payload: Any, log_errors: Optional[List[dict]] = None, video: Optional[str] = None, step: Optional[int] = None) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    except Exception as exc:
        if isinstance(log_errors, list):
            log_errors.append({"video": video, "step": step, "message": f"Failed writing {path.name}: {exc}"})


def append_log_errors(run_dir: Path, errors: List[dict]) -> None:
    """Safely merge errors into <run_dir>/log_errors.json."""
    try:
        log_path = run_dir / "log_errors.json"
        existing = []
        if log_path.is_file():
            try:
                loaded = json.loads(log_path.read_text(encoding="utf-8"))
                if isinstance(loaded, list):
                    existing = loaded
            except Exception:
                existing = []
        existing.extend(errors or [])
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text(json.dumps(existing, indent=2, ensure_ascii=False), encoding="utf-8")
    except Exception:
        pass


def get_git_info(repo_dir: Optional[Path] = None) -> tuple[Optional[str], Optional[bool]]:
    cwd = str(repo_dir or Path(__file__).resolve().parent.parent)
    commit = None
    dirty = None
    try:
        r = subprocess.run(["git", "rev-parse", "HEAD"], cwd=cwd, capture_output=True, text=True, timeout=5)
        if r.returncode == 0:
            commit = r.stdout.strip() or None
    except Exception:
        pass
    try:
        # Only changes to tracked files count. Untracked files (the output/ run folders, datasets)
        # made every earlier run read git_dirty: true, so the flag said nothing.
        r = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=cwd,
                           capture_output=True, text=True, timeout=5)
        if r.returncode == 0:
            dirty = bool(r.stdout.strip())
    except Exception:
        pass
    return commit, dirty


def get_git_dirty_files(repo_dir: Optional[Path] = None) -> list:
    """Tracked files with uncommitted changes (recorded in run_info.json)."""
    cwd = str(repo_dir or Path(__file__).resolve().parent.parent)
    try:
        r = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=cwd,
                           capture_output=True, text=True, timeout=5)
        if r.returncode == 0:
            return [line[3:] for line in r.stdout.splitlines() if line.strip()]
    except Exception:
        pass
    return []


def infer_provider(model_name: Optional[str], api_base: Optional[str]) -> Optional[str]:
    if not model_name:
        return None
    m = str(model_name).strip().lower()
    b = str(api_base or "").strip().lower()
    if m.startswith("agy/"):
        return "agy"
    if "integrate.api.nvidia.com" in b:
        return "nvidia_nim"
    if "groq" in m or "groq.com" in b:
        return "groq"
    if "openrouter" in b:
        return "openrouter"
    if "gemini" in m and not b:
        return "google_gemini"
    if "/" in m:
        return m.split("/", 1)[0]
    return "openai_compatible"


def build_model_entry(
    model_name: Optional[str],
    api_base: Optional[str],
    temperature: Optional[float],
    seed: Optional[int],
    max_tokens: Optional[int],
    reasoning_effort: Optional[str] = None,
) -> Dict[str, Any]:
    if not model_name:
        return {
            "provider": None,
            "model": None,
            "api_base": None,
            "temperature": None,
            "seed": None,
            "max_tokens": None,
            "reasoning": None,
            "applied": None,
        }
    is_agy = str(model_name).strip().lower().startswith("agy/")
    reasoning_val = None
    if reasoning_effort is not None:
        reasoning_val = "off" if str(reasoning_effort).lower() in ("none", "off", "false", "0") else "on"
    return {
        "provider": infer_provider(model_name, api_base),
        "model": str(model_name),
        "api_base": None if is_agy else (str(api_base) if api_base else None),
        "temperature": temperature,
        "seed": seed,
        "max_tokens": max_tokens,
        "reasoning": reasoning_val,
        "applied": False if is_agy else True,
    }


def sanitize_config_for_log(config: Dict[str, Any]) -> Dict[str, Any]:
    """Return a JSON-serializable copy of config with API keys redacted."""
    out = {}
    for k, v in (config or {}).items():
        if "key" in k.lower() and v:
            out[k] = "***REDACTED***"
        else:
            try:
                json.dumps(v)
                out[k] = v
            except Exception:
                out[k] = str(v)
    return out


def compute_frame_coverage_within_1s(frame_times: List[float], duration: float) -> Dict[str, float]:
    """Compute how many seconds of [0, duration] are within 1.0s of at least one sent frame."""
    dur = float(duration or 0.0)
    if dur <= 0.0 or not frame_times:
        return {"seconds_with_a_sent_frame_within_1s": 0.0, "share_of_video": 0.0}
    intervals = sorted(
        (max(0.0, float(t) - 1.0), min(dur, float(t) + 1.0))
        for t in frame_times
        if t is not None
    )
    merged = []
    for s, e in intervals:
        if e <= s:
            continue
        if merged and s <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    covered = sum(e - s for s, e in merged)
    return {
        "seconds_with_a_sent_frame_within_1s": round(covered, 2),
        "share_of_video": round(min(1.0, covered / dur), 4),
    }


def build_video_info(
    video_id: str,
    source: Optional[str],
    video_meta: Optional[Dict[str, Any]],
    traj_dict: Optional[Dict[str, Any]],
    wall_time_s: float,
    finish_reason: str,
    error: Optional[str] = None,
    model_name: Optional[str] = None,
    vocab_mode: Optional[str] = None,
) -> Dict[str, Any]:
    meta = video_meta or {}
    duration = round(float(meta.get("duration", 0.0) or 0.0), 2)
    fps = round(float(meta.get("fps", 0.0) or 0.0), 2)
    num_frames = int(meta.get("num_frames", 0) or 0)

    steps = (traj_dict or {}).get("steps", []) if isinstance(traj_dict, dict) else []
    total_steps = len(steps)
    total_calls = 0
    tokens_in = 0
    tokens_out = 0
    has_tin = False
    has_tout = False
    all_frame_times: List[float] = []
    frames_sent_total = 0

    for s in steps:
        if not isinstance(s, dict):
            continue
        ft = s.get("frame_times")
        if isinstance(ft, list):
            all_frame_times.extend(ft)
        nf = s.get("num_frames")
        if isinstance(nf, int):
            frames_sent_total += nf
        for c in (s.get("model_calls") or []):
            if not isinstance(c, dict):
                continue
            total_calls += 1
            if c.get("tokens_in") is not None:
                tokens_in += int(c["tokens_in"])
                has_tin = True
            if c.get("tokens_out") is not None:
                tokens_out += int(c["tokens_out"])
                has_tout = True

    return {
        "video_id": video_id,
        "source": source,
        "model_name": model_name,
        "vocab_mode": vocab_mode,
        "duration": duration,
        "fps": fps,
        "num_frames": num_frames,
        "finish_reason": finish_reason,
        "error": error,
        "total_steps": total_steps,
        "total_model_calls": total_calls,
        "tokens_in": tokens_in if has_tin else None,
        "tokens_out": tokens_out if has_tout else None,
        "wall_time_s": round(float(wall_time_s), 2),
        "frames_sent_total": frames_sent_total,
        "coverage": compute_frame_coverage_within_1s(all_frame_times, duration),
    }


def build_run_info(
    run_name: str,
    created_at: str,
    finished_at: Optional[str],
    agent_mode: str,
    dataset: str,
    split: Optional[str],
    video_ids: List[str],
    model_name: str,
    api_base: Optional[str],
    judge_model_name: Optional[str],
    judge_api_base: Optional[str],
    lenient_enabled: bool,
    vocab_objects: List[str],
    vocab_predicates: List[str],
    settings: Dict[str, Any],
    counts: Dict[str, int],
    vocab_mode: Optional[str] = None,
    temperature: float = 0.2,
    seed: int = 42,
    max_tokens: int = 4096,
    reasoning_effort: Optional[str] = None,
) -> Dict[str, Any]:
    git_commit, git_dirty = get_git_info()
    vlm_entry = build_model_entry(model_name, api_base, temperature, seed, max_tokens, reasoning_effort)
    planner_entry = build_model_entry(model_name, api_base, temperature, seed, max_tokens, reasoning_effort)
    catalog_entry = build_model_entry(model_name, api_base, 0.0, seed, min(max_tokens, 2048), reasoning_effort) if agent_mode == "entity_anchored" else build_model_entry(None, None, None, None, None)
    answer_entry = build_model_entry(model_name, api_base, 0.1, seed, 8192 if "qwen" not in str(model_name).lower() else min(max_tokens, 2048), reasoning_effort)
    judge_entry = build_model_entry(judge_model_name, judge_api_base, 0.0, seed, 2048, None) if lenient_enabled else build_model_entry(None, None, None, None, None)

    resolved_vocab_mode = vocab_mode or ("reference" if (vocab_objects or vocab_predicates) else "none")
    return {
        "run_name": run_name,
        "created_at": created_at,
        "finished_at": finished_at,
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "git_dirty_files": get_git_dirty_files(),
        "command_line": " ".join(sys.argv),
        "agent_mode": agent_mode,
        "dataset": dataset,
        "split": split,
        "video_ids": list(video_ids),
        "models": {
            "vlm": vlm_entry,
            "planner": planner_entry,
            "catalog": catalog_entry,
            "answer": answer_entry,
            "judge": judge_entry,
        },
        "vocab_mode": resolved_vocab_mode,
        "vocab_objects": list(vocab_objects),
        "vocab_predicates": list(vocab_predicates),
        "settings": sanitize_config_for_log(settings),
        "counts": counts,
    }
