#!/usr/bin/env python3
"""Train the tiny frame scorer for --frame_select learned. No model calls.

Each second of a train video is one example. Label = 1 when a human relation starts or ends
within 1 s of it, or a short relation (< 4.6 s) covers it: these are the moments uniform frames
miss (Test 1: short relations 30% of the never-seen misses). Features come from the 1 fps scan
(busy score, neighbours, scene cuts, position in the video). The model is a logistic regression
(numpy only); weights are saved as JSON.

The 40 dev videos are EXCLUDED (pass their finished run with --exclude_run), so dev results
stay fair. Val is never touched.

Example:
  python -m tools.harness.train_frame_scorer --dataset_root ./datasets \
      --gt_file "./datasets/PVSG dataset.json" --split train \
      --exclude_run output/interp40_base --out output/harness/frame_scorer.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.harness.common import SHORT_SECONDS, cached_base_scan, dev_ids_from_run, find_videos, load_gt  # noqa: E402
from videoseek.harness.frames import per_second_features  # noqa: E402


def labels_for(times, relations):
    t = np.asarray(times)
    y = np.zeros(len(t))
    for _, _, _, spans in relations:
        for a, b in spans:
            y[np.abs(t - a) <= 1.0] = 1
            y[np.abs(t - b) <= 1.0] = 1
            if b - a < SHORT_SECONDS:
                y[(t >= a - 0.5) & (t <= b + 0.5)] = 1
    return y


def fit_logistic(X, y, l2=1e-2, iters=3000, lr=0.5):
    mu, sd = X.mean(0), X.std(0)
    sd[sd == 0] = 1.0
    Z = (X - mu) / sd
    w = np.zeros(Z.shape[1])
    b = 0.0
    pos = max(y.mean(), 1e-3)
    sw = np.where(y == 1, 0.5 / pos, 0.5 / max(1 - pos, 1e-3))  # balance the classes
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(Z @ w + b)))
        g = sw * (p - y)
        w -= lr * (Z.T @ g / len(y) + l2 * w)
        b -= lr * g.mean()
    return w, b, mu, sd


def auc(score, y):
    order = np.argsort(score)
    ranks = np.empty(len(score))
    ranks[order] = np.arange(1, len(score) + 1)
    npos, nneg = y.sum(), len(y) - y.sum()
    if npos == 0 or nneg == 0:
        return float("nan")
    return float((ranks[y == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset_root", default="./datasets")
    ap.add_argument("--gt_file", default="./datasets/PVSG dataset.json")
    ap.add_argument("--datasets", default="vidor,epic_kitchen,ego4d")
    ap.add_argument("--split", default="train")
    ap.add_argument("--exclude_run", required=True, help="finished run whose videos are the dev set (excluded)")
    ap.add_argument("--scan_features", default="auto", choices=["auto", "clip", "pixels"])
    ap.add_argument("--cache_dir", default="output/harness/scan_cache")
    ap.add_argument("--out", default="output/harness/frame_scorer.json")
    args = ap.parse_args()
    if args.split == "val":
        sys.exit("refusing to train on val")

    gt_data, gt = load_gt(args.gt_file)
    dev = dev_ids_from_run(args.exclude_run)
    vids = [v for v in find_videos(args.dataset_root, gt_data, args.datasets.split(","), args.split) if v[1] not in dev]
    print(f"training on {len(vids)} videos ({len(dev)} dev videos excluded)")
    Xs, ys, groups, names, feats_kind = [], [], [], None, set()
    for i, (ds, vid, path) in enumerate(vids, 1):
        scan = cached_base_scan(path, args.cache_dir, args.scan_features)
        feats_kind.add(scan.get("features"))
        X, names = per_second_features(scan["times"], scan["busy"], scan["sim_prev"], scan["cuts"], scan["duration"])
        Xs.append(X)
        ys.append(labels_for(scan["times"], gt.get(vid, {}).get("relations", [])))
        groups += [i] * len(X)
        if i % 25 == 0:
            print(f"  scanned {i}/{len(vids)}")
    X, y, groups = np.concatenate(Xs), np.concatenate(ys), np.asarray(groups)

    # 5-fold by video: how well does the score rank the label seconds? (AUC; 0.5 = chance)
    rng = np.random.default_rng(0)
    fold_of = {g: f for g, f in zip(np.unique(groups), rng.permutation(len(np.unique(groups))) % 5)}
    folds = np.asarray([fold_of[g] for g in groups])
    aucs, busy_aucs = [], []
    bi = names.index("busy")
    for f in range(5):
        tr, te = folds != f, folds == f
        w, b, mu, sd = fit_logistic(X[tr], y[tr])
        aucs.append(auc(((X[te] - mu) / sd) @ w + b, y[te]))
        busy_aucs.append(auc(X[te][:, bi], y[te]))
    w, b, mu, sd = fit_logistic(X, y)
    model = {"features": names, "weights": w.tolist(), "bias": float(b), "mean": mu.tolist(), "std": sd.tolist(),
             "scan_features": sorted(feats_kind), "train_videos": len(vids), "excluded_dev_videos": len(dev),
             "positive_rate": float(y.mean()),
             "cv_auc_learned": float(np.nanmean(aucs)), "cv_auc_busy_only": float(np.nanmean(busy_aucs))}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(model, indent=2))
    print(json.dumps({k: model[k] for k in ("train_videos", "positive_rate", "cv_auc_learned", "cv_auc_busy_only")}, indent=2))
    print("weights:", {n: round(float(v), 3) for n, v in zip(names, w)})
    print("saved", args.out)


if __name__ == "__main__":
    main()
