"""S7 first experiment: seeded sampling from a uniform/activity mixture only."""
import hashlib
import json
from pathlib import Path

import numpy as np

WEIGHTS = {"overview": 0.65, "skim": 0.25}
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
    return {"method": "dino8", "times": times.tolist(), "score": score.tolist(),
            "video_id": video_id, "summary": {"method": "dino8", "source": SOURCE,
            "uniform_weights": WEIGHTS, "seed": 42, "tau": data["tau"]}}


def probabilities(activity, kind):
    activity = np.asarray(activity, dtype=float)
    uniform = np.full(len(activity), 1.0 / len(activity))
    total = activity.sum()
    if total == 0:
        return uniform
    w = WEIGHTS[kind]
    return w * uniform + (1 - w) * activity / total


def sample(scan, fps, frames, lo, hi, kind):
    # Interpolate the 1 Hz map onto actual video frames, including short skims.
    start = int(np.clip(np.ceil(lo * fps - 1e-7), 0, frames - 1))
    stop = int(np.clip(np.floor(hi * fps + 1e-7), start, frames - 1))
    candidates = np.arange(start, stop + 1)
    if len(candidates) <= 8:
        return candidates
    scores = np.interp(candidates / fps, scan["times"], scan["score"])
    seed = f"42:{scan['video_id']}:{kind}:{start}:{stop}".encode()
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(seed).digest()[:8], "little"))
    return np.sort(rng.choice(candidates, 8, replace=False, p=probabilities(scores, kind)))
