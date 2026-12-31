"""Frame choice switches: --frame_select scout | scores (version 5).

uniform (default): photos evenly spread over the window, as in Aditi's agent.

scout (S7 starting point, hand-made, no training):
  a cheap 1 fps scan (CLIP if installed, else small pixel features); busy = 1 - similarity of a
  second to its neighbours; peaks = busy above mean + 2 spread.
  overview = first and last second, the middle of every scene, then the top peaks
  skim     = window start and end, 3 frames around each peak (-0.5 s, 0, +0.5 s), no
             near-duplicates, and at least one frame every 15 s (safety)

scores (S7 or S8): one score file per video, <frame_scores_dir>/<video_id>.json:
  {"video_id": "...", "fps": 1, "t0": 0.5,            # value i is about time t0 + i / fps
   "boundary": [...],                                  # chance a relation starts/ends here
   "short": [...], "active": [...],                    # optional
   "source": "s8 stage vidor100+pvsg100"}               # free text, logged
  (a file with one list called "score" also works, e.g. Aditi's S7 action peaks)
  Selection with the SAME number of photos as uniform (matched budget):
    1. coverage: half the photos evenly spread, both window ends included
    2. peaks of boundary (+ 0.5 x short), best first, at least 2 s apart: two photos per peak,
       0.5 s before and 0.5 s after, so the agent sees the moment before and after the change
    3. any photos left: the middle of the biggest gap
  Focus is not changed (8 photos in <= 4 s are already 0.5 s apart).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

SAFETY_GAP = 15.0     # seconds: at least one frame this often
MIN_GAP = 0.4         # seconds: two selected frames closer than this count as duplicates


# ------------------------------------------------------------------ features
_CLIP = None


def _load_clip():
    global _CLIP
    if _CLIP is not None:
        return _CLIP
    try:
        import torch
        import open_clip
        model, _, preprocess = open_clip.create_model_and_transforms("ViT-B-32", pretrained="openai")
        model.eval()
        _CLIP = ("open_clip", model, preprocess, torch)
        return _CLIP
    except Exception:
        pass
    try:
        import torch
        from transformers import CLIPModel, CLIPProcessor
        model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").eval()
        proc = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
        _CLIP = ("transformers", model, proc, torch)
        return _CLIP
    except Exception:
        _CLIP = False
        return _CLIP


def _clip_features(frames):
    kind, model, prep, torch = _CLIP
    from PIL import Image
    imgs = [Image.fromarray(f) for f in frames]
    out = []
    with torch.no_grad():
        for i in range(0, len(imgs), 32):
            batch = imgs[i:i + 32]
            if kind == "open_clip":
                x = torch.stack([prep(im) for im in batch])
                e = model.encode_image(x)
            else:
                x = prep(images=batch, return_tensors="pt")
                e = model.get_image_features(**x)
            out.append(e.float().cpu().numpy())
    return np.concatenate(out, axis=0)


def _pixel_features(frames):
    from PIL import Image
    feats = []
    for f in frames:
        im = Image.fromarray(f)
        g = np.asarray(im.convert("L").resize((16, 16)), dtype=np.float32).ravel() / 255.0
        small = np.asarray(im.resize((32, 32)), dtype=np.float32) / 255.0
        hist = np.concatenate([np.histogram(small[..., c], bins=8, range=(0, 1))[0] for c in range(3)]).astype(np.float32)
        hist /= max(hist.sum(), 1.0)
        feats.append(np.concatenate([g - g.mean(), hist * 4.0]))
    return np.stack(feats)


def _unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)


def base_scan(vr, scan_features: str = "auto", scan_fps: float = 1.0) -> dict:
    """The model-free part of the scan (cacheable): times, busy score, scene cuts."""
    fps = float(vr.get_avg_fps())
    n = len(vr)
    duration = (n - 1) / fps if n > 1 else 0.0
    times = np.arange(0.0, max(duration, 0.0) + 1e-6, 1.0 / float(scan_fps))
    if len(times) == 0 or times[-1] < duration - 0.25:
        times = np.append(times, duration)
    idx = np.clip(np.round(times * fps).astype(int), 0, n - 1)
    frames = vr.get_batch(list(idx)).asnumpy() if hasattr(vr, "get_batch") else np.stack([vr[i].asnumpy() for i in idx])

    want = str(scan_features or "auto").lower()
    feature_kind = "pixels"
    if want in ("auto", "clip") and _load_clip():
        try:
            feats = _clip_features(frames)
            feature_kind = "clip"
        except Exception:
            feats = _pixel_features(frames)
    else:
        feats = _pixel_features(frames)
    if want == "clip" and feature_kind != "clip":
        feature_kind = "pixels (clip requested but not installed)"
    feats = _unit(feats.astype(np.float32))

    sim_prev = np.ones(len(times), dtype=np.float32)
    sim_prev[1:] = (feats[1:] * feats[:-1]).sum(1)
    sim_next = np.ones(len(times), dtype=np.float32)
    sim_next[:-1] = sim_prev[1:]
    busy = 1.0 - (sim_prev + sim_next) / 2.0
    if len(busy) > 1:
        busy[0], busy[-1] = 1.0 - sim_next[0], 1.0 - sim_prev[-1]

    # scene cuts: similarity to the previous second far below normal
    d = 1.0 - sim_prev[1:]
    cut_thr = (np.median(d) + 4.0 * (np.median(np.abs(d - np.median(d))) + 1e-3)) if len(d) else 1.0
    cuts = [float(times[i + 1]) for i in np.where(d > max(cut_thr, 0.25))[0]]
    bounds = [0.0] + cuts + [float(duration)]
    scenes = [[bounds[i], bounds[i + 1]] for i in range(len(bounds) - 1) if bounds[i + 1] > bounds[i]]
    return {
        "times": times.astype(float).tolist(),
        "busy": busy.astype(float).tolist(),
        "sim_prev": sim_prev.astype(float).tolist(),
        "scenes": scenes,
        "cuts": cuts,
        "duration": float(duration),
        "fps": fps,
        "features": feature_kind,
    }


def finish_scan(base: dict, method: str = "scout", budget: str = "matched") -> dict:
    """Add the per-second score used by scout (the busy score)."""
    scan = dict(base)
    scan.update({
        "score": np.asarray(base["busy"], dtype=float).tolist(),
        "budget": (budget or "matched").lower(),
        "method": "scout",
        "summary": {"method": "scout", "features": base.get("features"), "scan_frames": len(base["times"]),
                    "scenes": len(base["scenes"])},
    })
    return scan


def scan_video(vr, config: dict) -> dict:
    """1 fps scan used by the agent for the whole video."""
    base = base_scan(vr, config.get("scan_features", "auto"), float(config.get("scan_fps", 1.0)))
    return finish_scan(base, "scout", config.get("frame_budget", "matched"))


# ------------------------------------------------------------------ score files (S7 / S8)
BRACKET = 0.5     # seconds before and after a predicted boundary
PEAK_GAP = 2.0    # seconds between two peaks


def load_score_scan(scores_dir, video_id: str, duration: float, config: dict | None = None) -> dict:
    """Read <scores_dir>/<video_id>.json. A missing or broken file falls back to uniform photos
    (logged in harness_log.json -> frame_scan, so a run can be checked afterwards)."""
    path = Path(scores_dir or ".") / f"{video_id}.json"
    summary = {"method": "scores", "file": str(path), "missing": False}
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
        key = "boundary" if "boundary" in d else "score"
        score = np.asarray(d[key], dtype=float)
        if "short" in d and key == "boundary" and len(d["short"]) == len(score):
            score = score + 0.5 * np.asarray(d["short"], dtype=float)
        fps = float(d.get("fps", 1.0) or 1.0)
        t0 = float(d.get("t0", 0.5 / fps))
        times = (t0 + np.arange(len(score)) / fps).tolist()
        summary.update({"source": d.get("source"), "seconds": len(score), "key": key})
        return {"method": "scores", "times": times, "score": score.tolist(), "duration": float(duration),
                "budget": "matched", "summary": summary}
    except Exception as exc:  # never crash the video
        summary.update({"missing": True, "error": f"{type(exc).__name__}: {exc}"})
        print(f"warning: no usable frame score file for {video_id}: {exc} (uniform photos used)")
        return {"method": "uniform_fallback", "summary": summary}


def score_peaks(times, score, lo, hi, min_gap=PEAK_GAP):
    """Local maxima inside [lo, hi] above the window mean + 0.5 spread, best first, >= min_gap apart."""
    t, s = np.asarray(times, dtype=float), np.asarray(score, dtype=float)
    m = np.where((t >= lo) & (t <= hi))[0]
    if len(m) < 3:
        return []
    w = s[m]
    thr = w.mean() + 0.5 * w.std()
    cand = []
    for i in m:
        left = s[i - 1] if i > 0 else -np.inf
        right = s[i + 1] if i + 1 < len(s) else -np.inf
        if s[i] > thr and s[i] >= left and s[i] >= right:
            cand.append((float(s[i]), float(t[i])))
    cand.sort(reverse=True)
    out = []
    for _, x in cand:
        if all(abs(x - y) >= min_gap for y in out):
            out.append(x)
    return out


def plan_times_scores(scan: dict, lo: float, hi: float, n: int):
    """Matched budget: coverage half, bracketed peaks, then fill the biggest gaps."""
    n = max(1, int(n))
    lo, hi = float(lo), float(hi)
    if n == 1 or hi - lo <= MIN_GAP:
        return [(lo + hi) / 2], {"peaks": 0, "selected": 1, "uniform_count": n}
    sel = []
    n_cov = max(2, int(math.ceil(n / 2)))
    for x in np.linspace(lo, hi, n_cov):
        _add(sel, x, lo, hi)
    peaks = score_peaks(scan["times"], scan["score"], lo, hi)
    used = 0
    for p in peaks:
        room = n - len(sel)
        if room <= 0:
            break
        added = False
        if room >= 2:
            added = _add(sel, p - BRACKET, lo, hi) | _add(sel, p + BRACKET, lo, hi)
        if not added and len(sel) < n:
            added = _add(sel, p, lo, hi)
        used += int(added)
    while len(sel) < n:
        xs = sorted(sel)
        gaps = [(b - a, a, b) for a, b in zip(xs, xs[1:])]
        if not gaps:
            break
        g, a, b = max(gaps)
        if g < 2 * MIN_GAP or not _add(sel, (a + b) / 2, lo, hi):
            break
    sel = sorted(sel)
    return sel, {"peaks": len(peaks), "peaks_used": used, "selected": len(sel), "uniform_count": n}


# ------------------------------------------------------------------ selection
def _peaks(times, score, lo, hi, k_std=2.0):
    t, s = np.asarray(times), np.asarray(score)
    m = (t >= lo) & (t <= hi)
    if m.sum() < 3:
        return []
    thr = s.mean() + k_std * s.std()  # whole-video statistics: a busy window keeps its peaks
    out = []
    for i in np.where(m)[0]:
        left = s[i - 1] if i > 0 else -np.inf
        right = s[i + 1] if i + 1 < len(s) else -np.inf
        if s[i] >= thr and s[i] >= left and s[i] >= right:
            out.append((float(s[i]), float(t[i])))
    out.sort(reverse=True)
    return [x[1] for x in out]


def _add(sel, t, lo, hi, gap=MIN_GAP):
    t = min(max(float(t), lo), hi)
    if all(abs(t - x) >= gap for x in sel):
        sel.append(t)
        return True
    return False


def plan_times(scan: dict, lo: float, hi: float, n_uniform: int, kind: str):
    """Return (times, info). kind: overview | skim."""
    times, score = scan["times"], scan["score"]
    budget = scan.get("budget", "matched")
    k_std = 2.0
    must, ranked = [], []
    # overview frames must be spread out: gap grows with the span (skim keeps 0.4 s)
    gap = max(MIN_GAP, (hi - lo) / (3.0 * max(n_uniform, 1))) if kind == "overview" else MIN_GAP
    _add(must, lo, lo, hi)
    _add(must, hi, lo, hi)
    peaks = _peaks(times, score, lo, hi, k_std=k_std)
    if kind == "overview":
        for a, b in scan["scenes"]:
            ranked.append((0, (a + b) / 2))
        for p in peaks:
            ranked.append((1, p))
    else:
        for p in peaks:
            ranked.append((0, p))
        for p in peaks:
            ranked.append((1, p - 0.5))
            ranked.append((1, p + 0.5))
    # safety: at least one frame every SAFETY_GAP seconds
    safety = []
    span = hi - lo
    if span > SAFETY_GAP:
        k = int(math.ceil(span / SAFETY_GAP))
        safety = [lo + span * (i + 0.5) / k for i in range(k)]

    if budget == "adaptive":
        cap = max(2, 2 * n_uniform)
        sel = list(must)
        for t in safety:
            _add(sel, t, lo, hi, gap)
        for _, t in sorted(ranked, key=lambda x: x[0]):
            if len(sel) >= cap:
                break
            _add(sel, t, lo, hi, gap)
        if len(sel) < 2:
            for t in np.linspace(lo, hi, max(2, n_uniform)):
                _add(sel, t, lo, hi, gap)
    else:
        n = max(1, n_uniform)
        sel = list(must)[:n]
        order = [t for _, t in sorted(ranked, key=lambda x: x[0])]
        # safety frames are interleaved after the first ranked items so long windows keep coverage
        queue = order[:2] + safety + order[2:]
        for t in queue:
            if len(sel) >= n:
                break
            _add(sel, t, lo, hi, gap)
        if len(sel) < n:  # fill with the highest-scoring remaining seconds, then uniform
            t_arr, s_arr = np.asarray(times), np.asarray(score)
            m = (t_arr >= lo) & (t_arr <= hi)
            for i in np.argsort(-s_arr[m]):
                if len(sel) >= n:
                    break
                _add(sel, t_arr[m][i], lo, hi, gap)
            for t in np.linspace(lo, hi, n + 2):
                if len(sel) >= n:
                    break
                _add(sel, t, lo, hi, gap)
    sel = sorted(sel)
    return sel, {"peaks": len(peaks), "selected": len(sel), "uniform_count": n_uniform}


def select_indices(scan: dict, vr, lo: float, hi: float, n_uniform: int, kind: str, config: dict):
    fps = float(vr.get_avg_fps())
    n = len(vr)
    method = scan.get("method")
    if method == "dino8":
        from .dino import sample
        return sample(scan, fps, n, lo, hi, kind)
    if method == "scores":
        times, _ = plan_times_scores(scan, float(lo), float(hi), int(n_uniform))
    elif method == "scout":
        times, _ = plan_times(scan, float(lo), float(hi), int(n_uniform), kind)
    else:  # uniform fallback (missing score file)
        times = list(np.linspace(float(lo), float(hi), max(1, int(n_uniform))))
    idx = sorted({int(min(max(round(t * fps), 0), n - 1)) for t in times})
    return np.asarray(idx, dtype=int)
