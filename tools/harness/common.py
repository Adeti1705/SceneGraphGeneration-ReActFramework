"""Shared helpers for the offline harness scripts (no model calls)."""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SHORT_SECONDS = 4.6   # lower quarter of PVSG train relation durations


def load_gt(path) -> dict:
    """{video_id: {"source": dataset, "relations": [(subj, pred, obj, [(start_s, end_s), ...]), ...]}}"""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    out = {}
    for rec in data.get("data", []):
        fps = float((rec.get("meta") or {}).get("fps") or 1.0)
        cats = {o.get("object_id"): str(o.get("category", "")).lower() for o in rec.get("objects", [])}
        rels = []
        for r in rec.get("relations", []) or []:
            if not isinstance(r, (list, tuple)) or len(r) < 4:
                continue
            s, o, p, spans = r[:4]
            sec = [(float(a) / fps, (float(b) + 1) / fps) for a, b in (spans or []) if b is not None]
            if sec:
                rels.append((cats.get(s, str(s)), re.sub(r"[_\-\s]+", " ", str(p)).strip().lower(), cats.get(o, str(o)), sec))
        out[str(rec.get("video_id"))] = {"relations": rels, "meta": rec.get("meta") or {}}
    return data, out


def find_videos(dataset_root, gt_data: dict, datasets, split: str):
    """[(dataset, video_id, path)] for the split, like evaluate_pvsg_benchmark.py."""
    out = []
    for ds in datasets:
        ids = set(gt_data.get("split", {}).get(ds, {}).get(split, []))
        vdir = Path(dataset_root) / ds / "videos"
        if not vdir.is_dir():
            print(f"warning: no folder {vdir}")
            continue
        for p in sorted(vdir.iterdir()):
            if p.suffix.lower() == ".mp4" and p.stem in ids:
                out.append((ds, p.stem, p))
    return out


def dev_ids_from_run(run_dir) -> set:
    """Video ids of a finished run (e.g. output/interp40_base = the 40 dev videos)."""
    info = json.loads((Path(run_dir) / "run_info.json").read_text(encoding="utf-8"))
    return set(info.get("video_ids", []))


def cached_base_scan(video_path, cache_dir, scan_features="auto"):
    """1 fps scan, cached as JSON per video so all scripts reuse it."""
    from decord import VideoReader
    from videoseek.harness.frames import base_scan
    cache = Path(cache_dir) / f"{Path(video_path).stem}.{scan_features}.json"
    if cache.is_file():
        return json.loads(cache.read_text())
    cache.parent.mkdir(parents=True, exist_ok=True)
    scan = base_scan(VideoReader(str(video_path)), scan_features)
    cache.write_text(json.dumps(scan))
    return scan
