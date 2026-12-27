"""Frame choice switches: --frame_select scout | learned.

Both methods start from a cheap scan of the video at 1 frame per second (no VLM call):
  features : CLIP image embeddings if open_clip or transformers+torch is installed, else small
             pixel features (16x16 grey thumbnail + colour histogram). The choice is logged.
  busy     : 1 - similarity of a second to its neighbours (how much changes there)
  scenes   : a cut where similarity to the previous second drops far below normal

Scout ("hand-made busy score"):
  peaks    = seconds whose busy score is above mean + 2 spread (local maxima)
  overview = first and last second, the middle of every scene, then the top peaks
  skim     = window start and end, 3 frames around each peak (-0.5 s, 0, +0.5 s),
             no near-duplicates, and at least one frame every 15 s (safety)
Learned:
  same selection, but the per-second score comes from a tiny logistic model trained on PVSG
  train videos (dev videos excluded) to predict where relations start, end or are short
  (tools/harness/train_frame_scorer.py).

Budget: "matched" keeps exactly the number of frames uniform sampling would send (fair
comparison); "adaptive" lets the number follow the busy moments (capped at 2x uniform).
Start/end coverage is built in: the first and last second are always selected for overview,
and window ends for skim (Test 1: misses in the start third 15%, end third 19%, middle 4%).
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


def finish_scan(base: dict, method: str, budget: str = "matched", scorer=None) -> dict:
    """Add the per-second score used for selection. method: scout | learned."""
    method = (method or "scout").lower()
    scan = dict(base)
    score = np.asarray(base["busy"], dtype=float)
    scorer_info = None
    if method == "learned":
        model = load_scorer(scorer) if isinstance(scorer, (str, Path)) or scorer is None else scorer
        score = score_with_model(model, base["times"], base["busy"], base["sim_prev"], base["cuts"], base["duration"])
        scorer_info = {"path": str(scorer) if isinstance(scorer, (str, Path)) else "in-memory",
                       "features": model.get("features")}
    scan.update({
        "score": np.asarray(score, dtype=float).tolist(),
        "budget": (budget or "matched").lower(),
        "method": method,
        "summary": {"method": method, "features": base.get("features"), "scan_frames": len(base["times"]),
                    "scenes": len(base["scenes"]), "scorer": scorer_info},
    })
    return scan


def scan_video(vr, config: dict) -> dict:
    """1 fps scan used by the agent for the whole video."""
    base = base_scan(vr, config.get("scan_features", "auto"), float(config.get("scan_fps", 1.0)))
    return finish_scan(base, config.get("frame_select"), config.get("frame_budget", "matched"), config.get("frame_scorer"))


# ------------------------------------------------------------------ learned scorer
def per_second_features(times, busy, sim_prev, cuts, duration):
    """Features for the learned scorer (same at train and run time)."""
    t = np.asarray(times, dtype=float)
    b = np.asarray(busy, dtype=float)
    sp = np.asarray(sim_prev, dtype=float)
    n = len(t)
    bl = np.concatenate([[b[0]], b[:-1]]) if n else b
    br = np.concatenate([b[1:], [b[-1]]]) if n else b
    z = (b - b.mean()) / (b.std() + 1e-6) if n else b
    pos = t / max(duration, 1e-6)
    cut_near = np.array([any(abs(x - c) <= 1.0 for c in cuts) for x in t], dtype=float)
    first = (t <= 3.0).astype(float)
    last = (t >= duration - 3.0).astype(float)
    cols = {
        "busy": b, "busy_z": z, "busy_left": bl, "busy_right": br, "change_prev": 1.0 - sp,
        "pos": pos, "pos_sq": pos ** 2, "start_third": (pos < 1 / 3).astype(float),
        "end_third": (pos > 2 / 3).astype(float), "first_3s": first, "last_3s": last,
        "cut_near": cut_near, "log_duration": np.full(n, math.log1p(duration)),
    }
    names = list(cols)
    return np.stack([cols[k] for k in names], axis=1) if n else np.zeros((0, len(names))), names


def load_scorer(path):
    if not path:
        raise ValueError("--frame_select learned needs --frame_scorer <path to frame_scorer.json>")
    return json.loads(Path(path).read_text(encoding="utf-8"))


def score_with_model(model, times, busy, sim_prev, cuts, duration):
    X, names = per_second_features(times, busy, sim_prev, cuts, duration)
    if names != model["features"]:
        raise ValueError("frame scorer was trained with other features; retrain it")
    mu, sd = np.asarray(model["mean"]), np.asarray(model["std"])
    w, b0 = np.asarray(model["weights"]), float(model["bias"])
    zx = (X - mu) / np.where(sd > 0, sd, 1.0)
    return 1.0 / (1.0 + np.exp(-(zx @ w + b0)))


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
    k_std = 2.0 if scan.get("method") == "scout" else 1.0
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
    times, _ = plan_times(scan, float(lo), float(hi), int(n_uniform), kind)
    idx = sorted({int(min(max(round(t * fps), 0), n - 1)) for t in times})
    return np.asarray(idx, dtype=int)
