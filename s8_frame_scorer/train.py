#!/usr/bin/env python3
"""Step 5: train the frame scorer in stages, starting from VidOR. Minutes per stage on one GPU.

Stages (--stages, default below). A stage "ds:P" adds the first P% of dataset ds (a fixed seeded
order, so 50% is inside 100%); every stage keeps all data of the stages before it:
  vidor:50  vidor:100  pvsg:50  pvsg:100  epic:50  epic:100  vidvrd:50  vidvrd:100  [svg2:50  svg2:100]
Each stage is trained FROM SCRATCH on all its data, DATASET-BALANCED: every batch draws its 64 s
windows from each dataset equally often (--dataset_weights changes the shares, e.g. svg2=0.5),
so a big dataset (SVG2's 20K machine-labelled clips, VidOR's 6,400, EPIC's long videos) cannot
drown the others, and nothing learnt earlier is forgotten. The feature normalisation and the
positive-class weights are dataset-balanced too (the mean over datasets, not over seconds). Each stage saves its weights:
  <out>/stage_01_vidor50/model.pt   (+ metrics.json: tuning AP per dataset, the data used)
  ...
  <out>/stages.md                   (one row per stage: the learning curve)
Early stopping and the choice of the saved weights use the TUNING videos (dev80, VidOR 300,
VidVRD 100, SVG2 500; only the clean ones: no dev80 clip that shares a recording with a test
clip), never the test videos. With --frozen, the labels must come from the frozen manifest.

Training: binary cross-entropy against the soft targets (labels.py), extra weight on the rare
positive seconds (capped at 20), AdamW, 64 s windows, batch 64.

Checks of what the model learns (--variant, run on the data of one stage; see run_s8.sh "checks"):
  full            the model above
  position_only   only the position features (t/duration, first/last 3 s, length): must lose
  shuffled        labels of another video of the same dataset: must fall to chance (else a leak)
  drop_A ... drop_D   without one feature group (which features matter)
  without_<ds>    without one dataset, judged on that dataset's tuning videos (does it carry over?)
  only_<ds>       one dataset alone: with without_<ds> and the full model this gives the
                  cross-dataset generalisation matrix (train on A, judge on B; evaluate.py)

Example:
  CUDA_VISIBLE_DEVICES=1 python s8_frame_scorer/train.py --labels s8_out/labels.jsonl \\
      --features s8_out/features --out s8_out/models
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
from scorer import (HEADS, ap_by_dataset, build_items, in_dim, make_model, predict, save_model,  # noqa: E402
                    seeded_order)

DEFAULT_STAGES = "vidor:50,vidor:100,pvsg:50,pvsg:100,epic:50,epic:100,vidvrd:50,vidvrd:100"
WINDOW = 64


def parse_stages(text):
    stages, frac = [], {}
    for part in text.split(","):
        ds, p = part.strip().split(":")
        frac = dict(frac)
        frac[ds] = float(p) / 100.0
        stages.append((f"{ds}{int(float(p))}", frac))
    return stages


def subset(train_items, fractions, seed):
    """The first P% of each dataset's videos in a fixed seeded order."""
    out = []
    for ds, f in fractions.items():
        its = [it for it in train_items if it.dataset == ds]
        order = seeded_order([it.video_id for it in its], seed, ds)
        keep = set(order[: int(math.ceil(f * len(order)))]) if f > 0 else set()
        out += [it for it in its if it.video_id in keep]
    return out


def shuffle_labels(items, seed):
    """L2: give every video the labels of another video of the same dataset (cut / padded)."""
    rng = np.random.default_rng(seed)
    for ds in {it.dataset for it in items}:
        its = [it for it in items if it.dataset == ds]
        ys = [it.y for it in its]
        perm = rng.permutation(len(its))
        for it, j in zip(its, perm):
            y = ys[j]
            T = len(it.x)
            it.y = y[:T] if len(y) >= T else np.concatenate([y, np.zeros((T - len(y), y.shape[1]), y.dtype)])
    return items


class Sampler:
    """Balanced windows: dataset uniform, video by length, window uniform inside the video."""

    def __init__(self, items, seed, weights=None):
        self.rng = np.random.default_rng(seed)
        self.by_ds = {}
        for it in items:
            self.by_ds.setdefault(it.dataset, []).append(it)
        self.ds = sorted(self.by_ds)
        w = np.array([float((weights or {}).get(d, 1.0)) for d in self.ds])
        self.ds_p = w / w.sum()
        self.p = {d: np.array([len(it.x) for it in v], float) / sum(len(it.x) for it in v) for d, v in self.by_ds.items()}

    def batch(self, n, D):
        X = np.zeros((n, WINDOW, D), np.float32)
        Y = np.zeros((n, WINDOW, len(HEADS)), np.float32)
        M = np.zeros((n, WINDOW), np.float32)
        for b in range(n):
            d = self.ds[self.rng.choice(len(self.ds), p=self.ds_p)]
            it = self.by_ds[d][self.rng.choice(len(self.by_ds[d]), p=self.p[d])]
            T = len(it.x)
            a = int(self.rng.integers(0, max(1, T - WINDOW + 1)))
            L = min(WINDOW, T - a)
            X[b, :L] = it.x[a:a + L]
            Y[b, :L] = it.y[a:a + L]
            M[b, :L] = 1.0
        return X, Y, M


def feature_stats(items):
    """Dataset-balanced mean and spread: the average of each dataset's own moments."""
    by = {}
    for it in items:
        x = it.x.astype(np.float64)
        n, s1, s2 = by.get(it.dataset, (0, 0.0, 0.0))
        by[it.dataset] = (n + len(x), s1 + x.sum(0), s2 + (x ** 2).sum(0))
    m1 = np.mean([s1 / max(n, 1) for n, s1, _ in by.values()], axis=0)
    m2 = np.mean([s2 / max(n, 1) for n, _, s2 in by.values()], axis=0)
    std = np.sqrt(np.maximum(m2 - m1 ** 2, 0.0))
    return m1.astype(np.float32), np.where(std > 1e-6, std, 1.0).astype(np.float32)


def positive_rate(items):
    """Dataset-balanced share of positive seconds per head."""
    by = {}
    for it in items:
        by.setdefault(it.dataset, []).append(it.y)
    return np.mean([np.concatenate(v).mean(0) for v in by.values()], axis=0)


def tune_score(ap_b, ap_s):
    vals = [v for v in (ap_b.get("macro"), ap_s.get("macro")) if v is not None and not math.isnan(v)]
    return float(np.mean(vals)) if vals else 0.0


def train_one(train_items, tune_items, groups, args, device, log=print):
    import torch
    D = in_dim(groups)
    torch.manual_seed(args.seed)
    model = make_model(D, args.hidden, tuple(args.dilations), args.dropout).to(device)
    mean, std = feature_stats(train_items)
    model.mean.copy_(torch.from_numpy(mean))
    model.std.copy_(torch.from_numpy(std))
    pos = positive_rate(train_items)
    pos_w = torch.tensor(np.clip((1 - pos) / np.maximum(pos, 1e-4), 1.0, 20.0), dtype=torch.float32, device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sampler = Sampler(train_items, args.seed, args.weights)
    best, best_state, bad, hist = -1.0, None, 0, []
    t0 = time.time()
    for step in range(1, args.steps + 1):
        model.train()
        X, Y, M = sampler.batch(args.batch, D)
        X, Y, M = (torch.from_numpy(a).to(device) for a in (X, Y, M))
        logit = model(X)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logit, Y, pos_weight=pos_w, reduction="none")
        loss = (loss.mean(-1) * M).sum() / M.sum().clamp(min=1.0)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % args.eval_every == 0 or step == args.steps:
            sc = predict(model, tune_items, device) if tune_items else []
            ap_b = ap_by_dataset(tune_items, sc, 0) if tune_items else {}
            ap_s = ap_by_dataset(tune_items, sc, 1) if tune_items else {}
            score = tune_score(ap_b, ap_s) if tune_items else -float(loss.item())
            hist.append({"step": step, "loss": round(float(loss.item()), 4), "tune": round(score, 4)})
            log(f"    step {step:5d}  loss {loss.item():.4f}  tune AP (boundary+short)/2 = {score:.4f}  ({time.time() - t0:.0f} s)")
            if score > best + 1e-4:
                best, bad = score, 0
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
                if bad >= args.patience:
                    log(f"    early stop at step {step}")
                    break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, {"best_tune": best, "history": hist, "pos_rate": pos.round(4).tolist()}


def evaluate_tune(model, tune_items, device):
    sc = predict(model, tune_items, device)
    return {h: ap_by_dataset(tune_items, sc, k) for k, h in enumerate(HEADS)}


def fmt_ap(d):
    return " ".join(f"{k}={v:.3f}" for k, v in d.items() if not (isinstance(v, float) and math.isnan(v)))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--features", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stages", default=DEFAULT_STAGES)
    ap.add_argument("--only_stage", default=None, help="train just this stage name (e.g. epic100)")
    ap.add_argument("--variant", default="full", help="full | position_only | shuffled | drop_A..drop_D | without_<dataset> | only_<dataset>")
    ap.add_argument("--dataset_weights", default="", help="share of batches per dataset, e.g. svg2=0.5 (default: all equal)")
    ap.add_argument("--frozen", default=None, help="frozen.json: refuse labels not made from the frozen manifest")
    ap.add_argument("--groups", default="A,B,C,D")
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--eval_every", type=int, default=250)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=1e-2)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--dilations", type=int, nargs="+", default=[1, 2, 4, 8])
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None)
    a = ap.parse_args(argv)

    import torch
    from common import check_frozen
    check_frozen(a.frozen, labels_path=a.labels)
    a.weights = {k: float(v) for k, v in (x.split("=") for x in a.dataset_weights.split(",") if x)}
    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    groups = [g.strip().upper() for g in a.groups.split(",") if g.strip()]
    v = a.variant
    if v.startswith("drop_"):
        groups = [g for g in groups if g != v[5:].upper()]
    position_only = v == "position_only"
    stages = parse_stages(a.stages)
    if a.only_stage:
        stages = [s for s in stages if s[0] == a.only_stage] or sys.exit(f"no stage {a.only_stage}")
    out = Path(a.out) / (v if v != "full" else "")
    out.mkdir(parents=True, exist_ok=True)
    print(f"device {device}; variant {v}; groups {groups}; {len(stages)} stage(s)")

    all_ds = sorted({ds for _, fr in stages for ds in fr})
    print("loading training videos ...")
    train_all = build_items(a.labels, a.features, {"s8_train"}, set(all_ds), groups, position_only)
    print("loading tuning videos ...")
    tune_items = [it for it in build_items(a.labels, a.features, {"tune"}, None, groups, position_only) if it.clean]
    if v == "shuffled":
        train_all = shuffle_labels(train_all, a.seed)
    left_out = v[len("without_"):] if v.startswith("without_") else None
    only = v[len("only_"):] if v.startswith("only_") else None

    rows = []
    all_names = [s[0] for s in parse_stages(a.stages)]
    for name, frac in stages:
        k = all_names.index(name) + 1
        if left_out:
            frac = {d: f for d, f in frac.items() if d != left_out}
        if only:
            frac = {d: f for d, f in frac.items() if d == only}
        tr = subset(train_all, frac, a.seed)
        if not tr:
            print(f"stage {name}: no training videos with features yet, skipped")
            continue
        counts = {d: sum(1 for it in tr if it.dataset == d) for d in sorted(frac)}
        secs = {d: int(sum(len(it.x) for it in tr if it.dataset == d)) for d in sorted(frac)}
        print(f"stage {k:02d} {name}: {counts} videos, {sum(secs.values()) / 3600:.1f} h")
        # early stopping only looks at the tuning videos of the datasets it trains on when a dataset is
        # held out (without_ / only_), so the held-out dataset stays truly unseen
        stop_items = [it for it in tune_items if it.dataset in frac] if (left_out or only) else tune_items
        model, info = train_one(tr, stop_items, groups, a, device)
        tune = evaluate_tune(model, tune_items, device) if tune_items else {}
        sdir = out / f"stage_{k:02d}_{name}"
        cfg = {"in_dim": in_dim(groups), "groups": groups, "hidden": a.hidden, "dilations": a.dilations,
               "position_only": position_only, "variant": v, "stage": name, "fractions": frac,
               "train_videos": counts, "train_seconds": secs, "seed": a.seed, "dataset_weights": a.weights,
               "balanced": "dataset"}
        save_model(sdir / "model.pt", model, cfg)
        (sdir / "metrics.json").write_text(json.dumps({"config": cfg, "train": info, "tune_ap": tune}, indent=1))
        print(f"  saved {sdir}/model.pt;  tune boundary AP: {fmt_ap(tune.get('boundary', {}))}")
        rows.append((k, name, counts, tune))

    if rows:
        tune_ds = sorted({d for _, _, _, t in rows for d in t.get("boundary", {}) if d != "macro"})
        lines = [f"# Stages ({v})", "", "Tuning AP per dataset (boundary / short), pooled over seconds.", "",
                 "| stage | training videos | " + " | ".join(tune_ds) + " | macro |", "|---|---|" + "---|" * (len(tune_ds) + 1)]
        for k, name, counts, t in rows:
            cells = [f"{t['boundary'].get(d, float('nan')):.3f} / {t['short'].get(d, float('nan')):.3f}" for d in tune_ds + ["macro"]]
            lines.append(f"| {k:02d} {name} | {sum(counts.values())} | " + " | ".join(cells) + " |")
        (out / "stages.md").write_text("\n".join(lines) + "\n")
        print("\n".join(lines))


if __name__ == "__main__":
    main()
