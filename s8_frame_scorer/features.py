#!/usr/bin/env python3
"""Step 4: per-second features of every video, one GPU per shard, resumable. No API calls.

For second i of a video (time t_i = i + 0.5 s) it reads the photo at t_i and two photos 0.25 s
apart (t_i - 0.125, t_i + 0.125) for motion, and stores <feat_dir>/<dataset>/<video id>.npz:

  group A  clip        (T, 512)  CLIP ViT-B/16 image embedding of the photo at t_i (unit length)
           clip_change (T, 5)    cosine distance to t-1, t+1, t-2, t+2 and to the mean of the last 5 s
  group B  motion      (T, 7)    pixel difference of the two photos 0.25 s apart, and of t_i vs t_i-1;
                                 RAFT-small optical flow (256 px): mean, 90th percentile, share of
                                 moving pixels; camera motion (median flow) and the motion left
                                 after removing it (things moving)
  group C  objects     (T, 13)   OWLv2 open-vocabulary boxes with the object words + "hand":
                                 objects found, appearing, disappearing, people, best person score;
                                 hands, hands touching an object, hands touching a person, best
                                 hand-object overlap, change in touching hands, best hand score;
                                 best person-object overlap and its change
  group D  structure   (T, 5)    shot cut (colour histogram jump); position t/duration, first 3 s,
                                 last 3 s, video length
  plus     times (T,), duration, fps, groups (which groups were really computed)

The dataset name and camera type are NOT stored as features (no shortcut per dataset).
Hands: the hand-object detector of Shan et al. is hard to install, so OWLv2 "hand" boxes and
box overlap stand in for the contact state.

Long videos (EPIC) are read as a stream and processed 64 s at a time, so memory stays small.

Sharding: the videos (manifest roles --roles, datasets --datasets) are sorted and shard i of n
takes every n-th one. Run one process per free GPU, for example GPUs 1, 3, 4 and 6:
  for i in 0 1 2 3; do g=$(echo 1 3 4 6 | cut -d' ' -f$((i+1)));
    CUDA_VISIBLE_DEVICES=$g nohup python s8_frame_scorer/features.py --manifest s8_out/splits/manifest_final.csv \\
      --root pvsg=datasets --root vidor=data/vidor/video --root vidvrd=data/vidvrd/videos --root epic=data/EPIC-KITCHENS \\
      --object_words "datasets/PVSG dataset.json" --out s8_out/features --shard $i --num_shards 4 \\
      > s8_out/logs/features_$i.log 2>&1 &
  done
A finished video is skipped when run again, so a stopped shard just restarts where it was.
Errors are written to <out>/errors_shard<i>.txt and the shard goes on.

--fake_models: small stand-ins for CLIP / RAFT / OWLv2 (no downloads; for the tests only).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import feature_path, parse_kv, read_manifest, video_path  # noqa: E402

GROUP_KEYS = {"A": ("clip", "clip_change"), "B": ("motion",), "C": ("objects",), "D": ("structure",)}
DIMS = {"clip": 512, "clip_change": 5, "motion": 7, "objects": 13, "structure": 5}
PEOPLE = {"adult", "child", "baby", "person", "man", "woman", "people", "boy", "girl"}
CHUNK = 64          # seconds processed at once
DT = 0.125          # the two motion photos are t - DT and t + DT
DECODE_SHORT = 360  # decode size (short side)


# ------------------------------------------------------------------ reading
def iter_seconds(path, short_side=DECODE_SHORT):
    """Stream a video once. Yields (duration, fps, T) first, then (i, photo_t, photo_minus, photo_plus)
    for every second i in order (RGB uint8, short side = short_side)."""
    import cv2
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise IOError(f"cannot open {path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if fps <= 0 or n <= 0:
        raise IOError(f"no fps/frame count for {path}")
    duration = n / fps
    T = max(1, int(math.ceil(duration - 1e-6)))
    yield duration, fps, T
    need = {}
    for i in range(T):
        for slot, dt in ((0, 0.0), (1, -DT), (2, DT)):
            t = min(max(i + 0.5 + dt, 0.0), max(duration - 1e-3, 0.0))
            need.setdefault(min(n - 1, int(round(t * fps))), []).append((i, slot))
    pending = {}
    last = None
    nxt = 0
    for idx in range(max(need) + 1):
        if not cap.grab():
            break
        if idx not in need:
            continue
        ok, fr = cap.retrieve()
        if not ok:
            continue
        h, w = fr.shape[:2]
        s = short_side / min(h, w)
        if s < 1.0:
            fr = cv2.resize(fr, (max(8, int(round(w * s))), max(8, int(round(h * s)))), interpolation=cv2.INTER_AREA)
        fr = fr[:, :, ::-1].copy()
        last = fr
        for i, slot in need[idx]:
            pending.setdefault(i, [None, None, None])[slot] = fr
        while nxt in pending and all(x is not None for x in pending[nxt]):
            yield (nxt, *pending.pop(nxt))
            nxt += 1
    cap.release()
    if last is None:
        raise IOError(f"no frames decoded from {path}")
    while nxt < T:  # the frame count was too high: repeat the last photo
        got = pending.pop(nxt, [None, None, None])
        yield (nxt, *[x if x is not None else last for x in got])
        nxt += 1


# ------------------------------------------------------------------ models
class Clip:
    def __init__(self, device):
        import open_clip
        import torch
        self.torch = torch
        self.device = device
        self.model, _, self.prep = open_clip.create_model_and_transforms("ViT-B-16", pretrained="openai", device=device)
        self.model.eval()

    def __call__(self, frames):
        from PIL import Image
        torch = self.torch
        x = torch.stack([self.prep(Image.fromarray(f)) for f in frames]).to(self.device)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=self.device.startswith("cuda")):
            e = self.model.encode_image(x).float()
        return torch.nn.functional.normalize(e, dim=-1).cpu().numpy()


class Flow:
    def __init__(self, device):
        import torch
        from torchvision.models.optical_flow import Raft_Small_Weights, raft_small
        self.torch = torch
        self.device = device
        w = Raft_Small_Weights.DEFAULT
        self.model = raft_small(weights=w, progress=False).to(device).eval()
        self.tf = w.transforms()

    def __call__(self, a_frames, b_frames):
        import cv2
        torch = self.torch

        def prep(frames):
            out = []
            for f in frames:
                h, w = f.shape[:2]
                s = 256 / min(h, w)
                f = cv2.resize(f, (int(round(w * s)) // 8 * 8, int(round(h * s)) // 8 * 8), interpolation=cv2.INTER_AREA)
                out.append(torch.from_numpy(f).permute(2, 0, 1))
            return torch.stack(out)

        a, b = self.tf(prep(a_frames), prep(b_frames))
        with torch.no_grad():
            flow = self.model(a.to(self.device), b.to(self.device))[-1].float().cpu().numpy()
        return flow_stats(flow)


def flow_stats(flow):
    """(N, 2, H, W) flow -> (N, 5): mean, p90, share moving (> 1 px), camera, things moving."""
    out = []
    for f in flow:
        mag = np.sqrt(f[0] ** 2 + f[1] ** 2)
        med = np.median(f.reshape(2, -1), axis=1)
        res = np.sqrt((f[0] - med[0]) ** 2 + (f[1] - med[1]) ** 2)
        out.append([mag.mean(), np.percentile(mag, 90), (mag > 1.0).mean(), float(np.hypot(*med)), res.mean()])
    return np.asarray(out, np.float32)


class Detector:
    def __init__(self, device, words, threshold=0.2, batch=4):
        import torch
        from transformers import Owlv2ForObjectDetection, Owlv2Processor
        self.torch = torch
        self.device = device
        name = "google/owlv2-base-patch16-ensemble"
        self.proc = Owlv2Processor.from_pretrained(name)
        self.model = Owlv2ForObjectDetection.from_pretrained(name).to(device).eval()
        self.words = list(dict.fromkeys(list(words) + ["hand"]))
        self.thr = float(threshold)
        self.batch = int(batch)

    def __call__(self, frames):
        """-> list of [(word, score, (x0, y0, x1, y1)), ...] per photo."""
        from PIL import Image
        torch = self.torch
        out = []
        for k in range(0, len(frames), self.batch):
            imgs = [Image.fromarray(f) for f in frames[k:k + self.batch]]
            inputs = self.proc(text=[self.words] * len(imgs), images=imgs, return_tensors="pt").to(self.device)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=self.device.startswith("cuda")):
                res = self.model(**inputs)
            sizes = torch.tensor([[max(i.size), max(i.size)] for i in imgs], device=self.device)  # OWLv2 pads to a square
            post = getattr(self.proc, "post_process_object_detection", None) or self.proc.post_process_grounded_object_detection
            dets = post(outputs=res, threshold=self.thr, target_sizes=sizes)
            for d in dets:
                out.append([(self.words[int(l)], float(s), tuple(float(x) for x in b))
                            for s, l, b in zip(d["scores"].cpu(), d["labels"].cpu(), d["boxes"].cpu())])
        return out


class FakeClip:
    """Random projection of a small thumbnail (deterministic): no download."""
    def __init__(self, *_):
        self.w = np.random.default_rng(0).normal(size=(16 * 16 * 3, 512)).astype(np.float32)

    def __call__(self, frames):
        import cv2
        x = np.stack([cv2.resize(f, (16, 16), interpolation=cv2.INTER_AREA).reshape(-1) / 255.0 for f in frames]).astype(np.float32)
        e = (x - 0.5) @ self.w
        return e / np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-6)


class FakeFlow:
    def __init__(self, *_):
        pass

    def __call__(self, a_frames, b_frames):
        d = np.asarray([np.abs(a.astype(np.float32) - b.astype(np.float32)).mean() / 255.0 for a, b in zip(a_frames, b_frames)])
        return np.stack([d, d * 2, (d > 0.05).astype(np.float32), d * 0.1, d * 0.9], axis=1).astype(np.float32)


class FakeDetector:
    def __init__(self, *_ , **__):
        pass

    def __call__(self, frames):
        out = []
        for f in frames:
            bright = float(f.mean()) / 255.0
            out.append([("adult", 0.5, (0, 0, 10, 20)), ("hand", 0.4, (5, 5, 8, 8))] +
                       ([("cup", 0.6, (6, 6, 12, 12))] if bright > 0.4 else []))
        return out


# ------------------------------------------------------------------ per-second numbers
def _grey(f, size=64):
    import cv2
    return cv2.resize(cv2.cvtColor(f, cv2.COLOR_RGB2GRAY), (size, size), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0


def _hist(f):
    import cv2
    hsv = cv2.cvtColor(cv2.resize(f, (64, 64), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2HSV)
    h = cv2.calcHist([hsv], [0, 1, 2], None, [8, 4, 4], [0, 180, 0, 256, 0, 256]).reshape(-1)
    return h / max(h.sum(), 1.0)


def clip_change(e):
    """(T, D) unit embeddings -> (T, 5) cosine distances."""
    T = len(e)
    out = np.zeros((T, 5), np.float32)
    for c, k in enumerate((-1, 1, -2, 2)):
        j = np.clip(np.arange(T) + k, 0, T - 1)
        out[:, c] = 1.0 - (e * e[j]).sum(1)
    cs = np.cumsum(np.vstack([np.zeros((1, e.shape[1]), e.dtype), e]), axis=0)
    for t in range(T):
        a = max(0, t - 5)
        if t > a:
            m = (cs[t] - cs[a]) / (t - a)
            out[t, 4] = 1.0 - float(e[t] @ m) / max(float(np.linalg.norm(m)), 1e-6)
    return out


def _inter(a, b):
    return max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))


def _area(a):
    return max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])


def _iou(a, b):
    i = _inter(a, b)
    return i / max(_area(a) + _area(b) - i, 1e-6)


def object_features(dets):
    """Per-photo detections (in time order) -> (T, 13)."""
    out = np.zeros((len(dets), 13), np.float32)
    prev_cats, prev_touch, prev_po = set(), 0.0, 0.0
    for t, d in enumerate(dets):
        people = [x for x in d if x[0] in PEOPLE]
        hands = [x for x in d if x[0] == "hand"]
        objs = [x for x in d if x[0] not in PEOPLE and x[0] != "hand"]
        cats = {x[0] for x in objs}
        touch_obj = sum(1 for h in hands if any(_inter(h[2], o[2]) / max(_area(h[2]), 1e-6) > 0.1 for o in objs))
        touch_per = sum(1 for h in hands if any(_inter(h[2], p[2]) / max(_area(h[2]), 1e-6) > 0.1 for p in people))
        best_ho = max((_inter(h[2], o[2]) / max(_area(h[2]), 1e-6) for h in hands for o in objs), default=0.0)
        po = max((_iou(p[2], o[2]) for p in people for o in objs), default=0.0)
        out[t] = [len(objs), len(cats - prev_cats) if t else 0, len(prev_cats - cats) if t else 0, len(people),
                  max((p[1] for p in people), default=0.0),
                  len(hands), touch_obj, touch_per, best_ho, abs(touch_obj - prev_touch) if t else 0,
                  max((h[1] for h in hands), default=0.0),
                  po, abs(po - prev_po) if t else 0]
        prev_cats, prev_touch, prev_po = cats, touch_obj, po
    return out


def structure_features(hists, duration):
    T = len(hists)
    out = np.zeros((T, 5), np.float32)
    for t in range(1, T):
        out[t, 0] = 0.5 * np.abs(hists[t] - hists[t - 1]).sum()
    times = np.arange(T) + 0.5
    out[:, 1] = times / max(duration, 1e-6)
    out[:, 2] = (times <= 3.0)
    out[:, 3] = (times >= duration - 3.0)
    out[:, 4] = math.log1p(duration) / math.log1p(600.0)
    return out


def extract_video(path, models, groups):
    """-> dict of arrays (see the top of this file)."""
    stream = iter_seconds(path)
    duration, fps, T = next(stream)
    clip_e, motion, dets, hists = [], [], [], []
    prev_grey = None
    buf = []

    def flush():
        nonlocal prev_grey
        if not buf:
            return
        cs = [b[1] for b in buf]
        if "A" in groups:
            clip_e.append(models["clip"](cs))
        if "B" in groups:
            pix = []
            for _, c, m, p in buf:
                g = _grey(c)
                pix.append([np.abs(_grey(m) - _grey(p)).mean(), np.abs(g - prev_grey).mean() if prev_grey is not None else 0.0])
                prev_grey = g
            fl = models["flow"]([b[2] for b in buf], [b[3] for b in buf]) if models.get("flow") else np.zeros((len(buf), 5), np.float32)
            motion.append(np.concatenate([np.asarray(pix, np.float32), fl], axis=1))
        if "C" in groups:
            dets.extend(models["detector"](cs) if models.get("detector") else [[] for _ in cs])
        hists.extend(_hist(c) for c in cs)
        buf.clear()

    for i, c, m, p in stream:
        buf.append((i, c, m, p))
        if len(buf) >= CHUNK:
            flush()
    flush()
    out = {"times": (np.arange(T) + 0.5).astype(np.float32), "duration": np.float32(duration), "fps": np.float32(fps)}
    if "A" in groups:
        e = np.concatenate(clip_e).astype(np.float32)
        out["clip"] = e.astype(np.float16)
        out["clip_change"] = clip_change(e)
    if "B" in groups:
        out["motion"] = np.concatenate(motion).astype(np.float32)
    if "C" in groups:
        out["objects"] = object_features(dets)
    out["structure"] = structure_features(hists, duration)
    out["groups"] = np.asarray(sorted(set(groups) | {"D"}))
    for k, d in DIMS.items():
        if k in out:
            assert out[k].shape == (T, d), (k, out[k].shape, T)
    return out


def load_models(args, groups):
    device = "cpu"
    if not args.fake_models:
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}", flush=True)
    words = []
    if args.object_words:
        g = json.loads(Path(args.object_words).read_text(encoding="utf-8"))
        objs = g.get("objects", {})
        words = list(objs.get("thing", [])) + list(objs.get("stuff", [])) if isinstance(objs, dict) else list(objs)
    words = words or ["person", "cup", "bottle", "table", "chair", "phone", "bag", "ball", "dog", "car", "knife", "plate"]
    m = {}
    if args.fake_models:
        m["clip"], m["flow"], m["detector"] = FakeClip(), FakeFlow(), FakeDetector()
        return m
    if "A" in groups:
        m["clip"] = Clip(device)
    if "B" in groups and args.flow == "raft":
        m["flow"] = Flow(device)
    if "C" in groups and args.detector == "owlv2":
        m["detector"] = Detector(device, words, threshold=args.det_threshold, batch=args.det_batch)
    return m


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True, help="manifest_final.csv")
    ap.add_argument("--root", action="append", default=[], help="DATASET=DIR (repeat), as for dedup.py")
    ap.add_argument("--pattern", action="append", default=[], help="DATASET=PATTERN (repeat)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--roles", default="s8_train,tune,test")
    ap.add_argument("--datasets", default="vidor,pvsg,epic,vidvrd,svg2,svg2test")
    ap.add_argument("--groups", default="A,B,C,D")
    ap.add_argument("--flow", default="raft", choices=["raft", "none"])
    ap.add_argument("--detector", default="owlv2", choices=["owlv2", "none"])
    ap.add_argument("--det_threshold", type=float, default=0.2)
    ap.add_argument("--det_batch", type=int, default=4)
    ap.add_argument("--object_words", default=None, help='JSON with "objects" (e.g. PVSG dataset.json): the detector words')
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0, help="at most this many videos (a quick test)")
    ap.add_argument("--fake_models", action="store_true")
    a = ap.parse_args(argv)

    groups = set(g.strip().upper() for g in a.groups.split(",") if g.strip())
    roots, pats = parse_kv(a.root), parse_kv(a.pattern)
    roles, dsets = set(a.roles.split(",")), set(a.datasets.split(","))
    rows = sorted((r for r in read_manifest(a.manifest) if r["role"] in roles and r["dataset"] in dsets and r["dataset"] in roots),
                  key=lambda r: (r["dataset"], r["video_id"]))
    mine = rows[a.shard::a.num_shards]
    if a.limit:
        mine = mine[: a.limit]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    todo = [r for r in mine if not feature_path(out, r["dataset"], r["video_id"]).is_file()]
    print(f"shard {a.shard}/{a.num_shards}: {len(mine)} videos, {len(mine) - len(todo)} already done, {len(todo)} to do", flush=True)
    if not todo:
        return
    models = load_models(a, groups)
    err = out / f"errors_shard{a.shard}.txt"
    t0, secs, ok_n, fails = time.time(), 0.0, 0, []
    for k, r in enumerate(todo, 1):
        p = video_path(r, roots, pats)
        dst = feature_path(out, r["dataset"], r["video_id"])
        try:
            if p is None or not p.is_file():
                raise FileNotFoundError(f"no video file {p}")
            arr = extract_video(p, models, groups)
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_name(dst.stem + ".tmp.npz")
            np.savez_compressed(tmp, **arr)
            tmp.replace(dst)
            secs += float(arr["duration"])
            ok_n += 1
        except Exception as exc:  # one bad video never stops the shard ...
            msg = f"{type(exc).__name__}: {exc}"
            with open(err, "a") as f:
                f.write(f"{r['dataset']}\t{r['video_id']}\t{msg}\n")
            fails.append(type(exc).__name__)
            if ok_n == 0 and len(fails) >= 3 and len(set(fails)) == 1:
                # ... but the same error on the first 3 videos is a setup problem (a missing package,
                # a wrong path): stop instead of failing on every video
                raise SystemExit(f"shard {a.shard}: the first {len(fails)} videos all failed with the same error:\n  {msg}\n"
                                 f"Fix it, delete {err}, and start again (finished videos are kept).")
        if k % 10 == 0 or k == len(todo):
            el = time.time() - t0
            print(f"  {k}/{len(todo)} videos ({len(fails)} failed, see {err.name}), {secs / 3600:.1f} h of video, "
                  f"{el / 60:.1f} min, {secs / max(el, 1e-6):.1f} video-seconds per second", flush=True)


if __name__ == "__main__":
    main()
