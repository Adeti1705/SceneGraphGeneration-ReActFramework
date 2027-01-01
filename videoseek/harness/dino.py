"""S7: Sequential Coverage-Aware Importance Sampling (DINOv2 patch activity + temporal/visual novelty)."""
import hashlib
import json
from pathlib import Path

import numpy as np

WEIGHTS = {"overview": 0.65, "skim": 0.25}
SIGMA_C = {"overview": 0.65, "skim": 0.45}  # strong temporal novelty in overview, moderate in skim
EPS = 0.15                                   # soft suppression floor
PRIOR_WEIGHT = 0.4                           # weaker suppression for prior overview frames during skim
SOURCE = "facebook/dinov2-small"


def load_map(folder, video_id, vr):
    path = Path(folder) / f"{video_id}.json"
    data = json.loads(path.read_text())
    fps = float(vr.get_avg_fps())
    times = np.asarray(data["times"], dtype=float)
    score = np.asarray(data["score"], dtype=float)
    expected = np.arange(0, len(vr), max(1, round(fps))) / fps
    if (data["video_id"] != video_id or data["source"] != SOURCE
            or data["frames"] != len(vr) or times.shape != expected.shape
            or not np.allclose(times, expected) or score.shape != times.shape
            or not np.isfinite(score).all() or np.any(score < 0)):
        raise ValueError(f"Invalid or mismatched S7 activity map: {path}")

    cls_arr = None
    cls_path = Path(folder) / f"{video_id}.cls.npz"
    if cls_path.is_file():
        with np.load(cls_path, allow_pickle=False) as cdata:
            raw_cls = np.asarray(cdata["cls"], dtype=np.float32)
        if raw_cls.ndim == 2 and raw_cls.shape[0] == len(times) and np.isfinite(raw_cls).all():
            norms = np.maximum(np.linalg.norm(raw_cls, axis=1, keepdims=True), 1e-8)
            cls_arr = raw_cls / norms

    return {
        "method": "dino8",
        "times": times.tolist(),
        "score": score.tolist(),
        "cls": cls_arr,
        "history": [],
        "video_id": video_id,
        "summary": {
            "method": "dino8",
            "source": SOURCE,
            "uniform_weights": WEIGHTS,
            "sigma_c": SIGMA_C,
            "eps": EPS,
            "prior_weight": PRIOR_WEIGHT,
            "has_cls": cls_arr is not None,
            "seed": 42,
            "tau": data["tau"],
        },
    }


def probabilities(activity, kind):
    activity = np.asarray(activity, dtype=float)
    uniform = np.full(len(activity), 1.0 / len(activity))
    total = activity.sum()
    if total == 0:
        return uniform
    w = WEIGHTS[kind]
    return w * uniform + (1 - w) * activity / total


def temporal_novelty(cand_times, selected_times, sigma):
    if not selected_times or sigma <= 0:
        return np.ones(len(cand_times), dtype=float)
    sel = np.asarray(selected_times, dtype=float)
    dist = np.min(np.abs(cand_times[:, None] - sel[None, :]), axis=1)
    return 1.0 - np.exp(-0.5 * (dist / sigma) ** 2)


def visual_novelty(cand_cls, selected_cls):
    if cand_cls is None or not selected_cls:
        return np.ones(len(cand_cls), dtype=float) if cand_cls is not None else None
    sel = np.stack(selected_cls, axis=0)
    max_cos = np.max(cand_cls @ sel.T, axis=1)
    nv = np.clip(1.0 - max_cos, 0.0, 2.0)
    hi = float(nv.max())
    return nv / hi if hi > 1e-8 else np.ones_like(nv)


def sample(scan, fps, frames, lo, hi, kind, k=8, beta=1.0):
    """Sequential coverage-aware importance sampling (Step 4).

    beta=1.0 uses temporal novelty alone (initial default); 0 <= beta < 1 blends
    temporal novelty with DINOv2 CLS visual novelty when scan['cls'] is present.
    """
    start = int(np.clip(np.ceil(lo * fps - 1e-7), 0, frames - 1))
    stop = int(np.clip(np.floor(hi * fps + 1e-7), start, frames - 1))
    candidates = np.arange(start, stop + 1)
    if len(candidates) <= k:
        return candidates

    cand_times = candidates / float(fps)
    scan_times = np.asarray(scan["times"], dtype=float)
    scores = np.interp(cand_times, scan_times, scan["score"])
    p0 = probabilities(scores, kind)

    window_sec = max(float(cand_times[-1] - cand_times[0]), 1e-3)
    c = SIGMA_C.get(kind, 0.5)
    sigma = max(c * window_sec / float(k), 1e-3)

    # Optional CLS embeddings mapped to nearest 1 Hz scan index (for beta < 1 ablation)
    cls_table = scan.get("cls")
    use_visual = (cls_table is not None) and (beta < 1.0)
    cand_cls = None
    if use_visual:
        nearest = np.clip(np.searchsorted(scan_times, cand_times), 0, len(scan_times) - 1)
        prev = np.maximum(nearest - 1, 0)
        choose_prev = np.abs(cand_times - scan_times[prev]) < np.abs(cand_times - scan_times[nearest])
        cls_idx = np.where(choose_prev, prev, nearest)
        cand_cls = cls_table[cls_idx]

    # Prior observation history (weaker suppression during skim so agent can revisit)
    prior_times = list(scan.get("history") or []) if kind == "skim" else []
    prior_factor = np.ones(len(candidates), dtype=float)
    if prior_times:
        nt_prior = temporal_novelty(cand_times, prior_times, sigma)
        prior_factor = (1.0 - PRIOR_WEIGHT) + PRIOR_WEIGHT * (EPS + (1.0 - EPS) * nt_prior)

    seed = f"42:{scan['video_id']}:{kind}:{start}:{stop}".encode()
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(seed).digest()[:8], "little"))

    available = np.ones(len(candidates), dtype=bool)
    selected_pos = []
    selected_times = []
    selected_cls = []

    for _ in range(k):
        nt = temporal_novelty(cand_times, selected_times, sigma)
        if use_visual and selected_cls:
            nv = visual_novelty(cand_cls, selected_cls)
            novelty = beta * nt + (1.0 - beta) * nv
        else:
            novelty = nt

        weights = p0 * prior_factor * (EPS + (1.0 - EPS) * novelty)
        weights = np.where(available, weights, 0.0)
        total = float(weights.sum())
        if total <= 0.0 or not np.isfinite(total):
            weights = np.where(available, 1.0, 0.0)
            total = float(weights.sum())
        probs = weights / total

        pos = int(rng.choice(len(candidates), p=probs))
        available[pos] = False
        selected_pos.append(pos)
        selected_times.append(float(cand_times[pos]))
        if use_visual:
            selected_cls.append(cand_cls[pos])

    if isinstance(scan.get("history"), list):
        scan["history"].extend(selected_times)

    return np.sort(candidates[selected_pos])
