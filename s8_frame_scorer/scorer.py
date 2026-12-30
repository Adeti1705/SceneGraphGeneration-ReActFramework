"""The S8 frame scorer: data loading, the model, scoring and average precision.

Model (about 0.3M weights): per-second features -> 1x1 projection to 128 numbers -> 4 residual
1-D convolution layers over time (kernel 3, dilations 1, 2, 4, 8: it sees about 15 s on each
side) -> 3 scores per second: boundary (a relation starts or ends here), short (a short relation
is happening), active (an action is happening).
"""
from __future__ import annotations

import hashlib
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import feature_path  # noqa: E402
from labels import load_labels, targets  # noqa: E402

GROUP_SLICES = {"A": ("clip", "clip_change"), "B": ("motion",), "C": ("objects",), "D": ("structure",)}
DIMS = {"clip": 512, "clip_change": 5, "motion": 7, "objects": 13, "structure": 5}
HEADS = ("boundary", "short", "active")


def in_dim(groups) -> int:
    return sum(DIMS[k] for g in groups for k in GROUP_SLICES[g])


def load_features(path, groups, position_only=False) -> np.ndarray:
    """(T, D) float32 in a fixed order (A, B, C, D). A group the file lacks is zeros."""
    z = np.load(path)
    T = int(len(z["times"]))
    cols = []
    for g in sorted(groups):
        for k in GROUP_SLICES[g]:
            cols.append(z[k].astype(np.float32) if k in z.files else np.zeros((T, DIMS[k]), np.float32))
    x = np.concatenate(cols, axis=1)
    if position_only:  # only t/duration, first 3 s, last 3 s, video length
        keep = np.zeros(x.shape[1], bool)
        keep[-4:] = True
        x = np.where(keep[None, :], x, 0.0).astype(np.float32)
    return x


class Item:
    __slots__ = ("dataset", "video_id", "role", "source", "x", "y", "duration", "agent_tune", "agent_test", "clean")

    def __init__(self, **kw):
        for k, v in kw.items():
            setattr(self, k, v)


def build_items(labels_path, feat_dir, roles, datasets=None, groups=("A", "B", "C", "D"), position_only=False,
                verbose=True):
    """Videos that have both labels and features."""
    labels = load_labels(labels_path)
    items, missing = [], 0
    for (ds, vid), lab in sorted(labels.items()):
        if lab["role"] not in roles or (datasets and ds not in datasets):
            continue
        fp = feature_path(feat_dir, ds, vid)
        if not fp.is_file():
            missing += 1
            continue
        x = load_features(fp, groups, position_only)
        dur = float(np.load(fp)["duration"])
        y = targets(lab["relations"], dur, n_seconds=len(x))
        items.append(Item(dataset=ds, video_id=vid, role=lab["role"], source=lab.get("source") or "",
                          x=x.astype(np.float16), y=y, duration=dur,
                          agent_tune=str(lab.get("agent_tune", "0")) == "1", agent_test=str(lab.get("agent_test", "0")) == "1",
                          clean=str(lab.get("clean", "1")) != "0"))
    if verbose:
        print(f"  {len(items)} videos with labels and features (roles {sorted(roles)}); {missing} without features yet")
    return items


def seeded_order(ids, seed=0, tag=""):
    return sorted(ids, key=lambda v: hashlib.sha1(f"{seed}:{tag}:{v}".encode()).hexdigest())


def average_precision(score, label) -> float:
    """AP of binary labels (numpy only). nan when there is no positive."""
    score, label = np.asarray(score, float), np.asarray(label, bool)
    if label.sum() == 0:
        return float("nan")
    order = np.argsort(-score, kind="stable")
    lab = label[order]
    tp = np.cumsum(lab)
    prec = tp / np.arange(1, len(lab) + 1)
    return float((prec * lab).sum() / lab.sum())


def ap_by_dataset(items, scores, head: int, threshold=0.5) -> dict:
    """{dataset: AP over all its seconds} plus "macro" (mean over datasets)."""
    out = {}
    for ds in sorted({it.dataset for it in items}):
        s = np.concatenate([sc[:, head] for it, sc in zip(items, scores) if it.dataset == ds])
        y = np.concatenate([it.y[:, head] for it in items if it.dataset == ds]) >= threshold
        out[ds] = average_precision(s, y)
    vals = [v for v in out.values() if not math.isnan(v)]
    out["macro"] = float(np.mean(vals)) if vals else float("nan")
    return out


def bootstrap_ap_diff(items, s_new, s_old, head, n_boot=500, seed=0, threshold=0.5):
    """Paired bootstrap over videos of AP(new) - AP(old), pooled over the given videos."""
    rng = np.random.default_rng(seed)
    idx = np.arange(len(items))

    def ap(sel, ss):
        s = np.concatenate([ss[i][:, head] for i in sel])
        y = np.concatenate([items[i].y[:, head] for i in sel]) >= threshold
        return average_precision(s, y)

    base = ap(idx, s_new) - ap(idx, s_old)
    boots = []
    for _ in range(n_boot):
        sel = rng.choice(idx, size=len(idx), replace=True)
        d = ap(sel, s_new) - ap(sel, s_old)
        if not math.isnan(d):
            boots.append(d)
    lo, hi = (np.percentile(boots, [2.5, 97.5]) if boots else (float("nan"), float("nan")))
    return {"diff": base, "lo": float(lo), "hi": float(hi)}


def change_score(item) -> np.ndarray:
    """The simple rule to beat: CLIP change to the neighbouring seconds (needs group A)."""
    x = item.x.astype(np.float32)
    c = x[:, 512:514].mean(1) if x.shape[1] >= 517 else np.zeros(len(x), np.float32)
    return np.stack([c, c, c], axis=1)


# ------------------------------------------------------------------ model (torch)
def make_model(in_features, hidden=128, dilations=(1, 2, 4, 8), dropout=0.1):
    import torch
    from torch import nn

    class Block(nn.Module):
        def __init__(self, d):
            super().__init__()
            self.conv = nn.Conv1d(hidden, hidden, 3, padding=d, dilation=d)
            self.norm = nn.GroupNorm(1, hidden)
            self.drop = nn.Dropout(dropout)

        def forward(self, h):
            return h + self.drop(torch.nn.functional.gelu(self.norm(self.conv(h))))

    class FrameScorer(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("mean", torch.zeros(in_features))
            self.register_buffer("std", torch.ones(in_features))
            self.proj = nn.Conv1d(in_features, hidden, 1)
            self.blocks = nn.ModuleList([Block(d) for d in dilations])
            self.head = nn.Conv1d(hidden, len(HEADS), 1)

        def forward(self, x):  # x: (B, T, D) -> logits (B, T, 3)
            x = (x - self.mean) / self.std
            h = self.proj(x.transpose(1, 2))
            for b in self.blocks:
                h = b(h)
            return self.head(h).transpose(1, 2)

    return FrameScorer()


def save_model(path, model, config: dict):
    import torch
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "config": config}, path)


def load_model(path, device="cpu"):
    import torch
    ck = torch.load(path, map_location=device, weights_only=False)
    cfg = ck["config"]
    m = make_model(cfg["in_dim"], cfg.get("hidden", 128), tuple(cfg.get("dilations", (1, 2, 4, 8))), 0.0)
    m.load_state_dict(ck["state_dict"])
    return m.to(device).eval(), cfg


def predict(model, items, device="cpu", max_len=4096):
    """Scores (T, 3) in 0..1 for each item (long videos in overlapping pieces)."""
    import torch
    out = []
    model.eval()
    with torch.no_grad():
        for it in items:
            x = torch.from_numpy(it.x.astype(np.float32))
            T = len(x)
            if T <= max_len:
                p = torch.sigmoid(model(x[None].to(device)))[0].cpu().numpy()
            else:
                p = np.zeros((T, len(HEADS)), np.float32)
                pad, step = 64, max_len - 128
                for a in range(0, T, step):
                    lo, hi = max(0, a - pad), min(T, a + step + pad)
                    q = torch.sigmoid(model(x[lo:hi][None].to(device)))[0].cpu().numpy()
                    p[a:min(T, a + step)] = q[a - lo:a - lo + min(T, a + step) - a]
            out.append(p)
    return out
