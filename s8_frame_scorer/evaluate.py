#!/usr/bin/env python3
"""Step 6: does the frame scorer choose better photos? Offline, no API calls.

On the TUNING videos while choosing (--role tune), and once at the end on the test videos
(--role test). For every dataset (and every PVSG source: vidor / epic_kitchen / ego4d):

1. Per-second average precision (AP) of boundary / short / active, for each model given, against:
   uniform (no information: AP = share of positive seconds) and the change score (the simple
   rule). With a paired 95% interval (re-sampling videos) for model minus change score.
2. Photos, with exactly the agent's planner (videoseek/harness/frames.py plan_times_scores), for
   the overview of the whole video at 8, 16, 24 and 32 photos, methods: uniform, change score, and
   each model:
   M1 coverage    share of relations with at least one photo inside (all / short / long)
   M2 bracketing  median seconds from each start and end to the nearest photo
   M3 best-case time overlap: the span from the first to the last photo inside the relation
                  (exact photos, no padding, as version 5) -> share with tIoU >= 0.3 / 0.5 / 0.7.
                  The best the agent could do if it named the relation in every photo where it is
   M4 the same as M3 for short relations (< 5 s) only
3. A cross-dataset matrix (model x dataset): with the only_<ds> and without_<ds> models of
   train.py this is the generalisation experiment (does a scorer trained elsewhere still work?).
Groups "<ds>_clean" leave out the clips that share a source recording across roles (PVSG's
Ego4D clips, see build_splits.py R1b).

Example:
  python s8_frame_scorer/evaluate.py --labels s8_out/labels.jsonl --features s8_out/features \\
      --model vidor100=s8_out/models/stage_02_vidor100/model.pt --model all=s8_out/models/stage_08_vidvrd100/model.pt \\
      --role tune --out s8_out/eval_tune
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import SHORT_SECONDS, load_agent_module, parse_kv  # noqa: E402
from labels import load_labels  # noqa: E402
from scorer import HEADS, average_precision, bootstrap_ap_diff, build_items, change_score, load_model, predict  # noqa: E402

BUDGETS = (8, 16, 24, 32)


def selection_score(sc):
    """What the agent uses: boundary + 0.5 x short (videoseek/harness/frames.py load_score_scan)."""
    return sc[:, 0] + 0.5 * sc[:, 1]


def tiou(a, b):
    inter = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    union = max(a[1], b[1]) - min(a[0], b[0])
    return inter / union if union > 0 else 0.0


def photo_metrics(rels, photos):
    """-> per relation: (covered, [distances of start and end to the nearest photo], best-case tIoU)."""
    ph = np.asarray(sorted(photos))
    out = []
    for s, p, o, a, b in rels:
        inside = ph[(ph >= a) & (ph <= b)]
        cov = len(inside) > 0
        dist = [float(np.min(np.abs(ph - x))) for x in (a, b)]
        t = tiou((inside[0], inside[-1]), (a, b)) if len(inside) >= 2 else 0.0
        out.append((cov, dist, t, (b - a) < SHORT_SECONDS))
    return out


def summarize(per):
    if not per:
        return {}
    cov = np.array([x[0] for x in per], float)
    short = np.array([x[3] for x in per], bool)
    d = np.array([v for x in per for v in x[1]], float)
    t = np.array([x[2] for x in per], float)
    r = {"relations": len(per), "M1_cover_all": cov.mean(), "M1_cover_short": cov[short].mean() if short.any() else float("nan"),
         "M1_cover_long": cov[~short].mean() if (~short).any() else float("nan"), "M2_median_s": float(np.median(d))}
    for th in (0.3, 0.5, 0.7):
        r[f"M3_tiou{th}"] = float((t >= th).mean())
        r[f"M4_short_tiou{th}"] = float((t[short] >= th).mean()) if short.any() else float("nan")
    return r


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--features", required=True)
    ap.add_argument("--model", action="append", default=[], help="NAME=path/to/model.pt (repeat)")
    ap.add_argument("--role", default="tune", choices=["tune", "test"])
    ap.add_argument("--datasets", default=None, help="comma list (default: all with this role)")
    ap.add_argument("--budgets", default=",".join(map(str, BUDGETS)))
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default=None)
    ap.add_argument("--frozen", default=None, help="frozen.json: refuse labels not made from the frozen manifest")
    a = ap.parse_args(argv)

    import torch
    from common import check_frozen
    check_frozen(a.frozen, labels_path=a.labels)
    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    frames = load_agent_module("frames")
    models = parse_kv(a.model)
    budgets = [int(x) for x in a.budgets.split(",")]
    dsets = set(a.datasets.split(",")) if a.datasets else None
    labels = load_labels(a.labels)

    scores, item_sets = {}, {}
    for name, path in models.items():
        m, cfg = load_model(path, device)
        its = build_items(a.labels, a.features, {a.role}, dsets, cfg["groups"], cfg.get("position_only", False))
        scores[name] = {(it.dataset, it.video_id): s for it, s in zip(its, predict(m, its, device))}
        item_sets[name] = its
    base_items = build_items(a.labels, a.features, {a.role}, dsets, ("A", "B", "C", "D"))
    keys = [(it.dataset, it.video_id) for it in base_items]
    for name in models:  # only videos every model can score
        keys = [k for k in keys if k in scores[name]]
    kset = set(keys)
    items = [it for it in base_items if (it.dataset, it.video_id) in kset]
    chg = {(it.dataset, it.video_id): change_score(it) for it in items}
    methods = ["change"] + list(models)
    get = lambda m, it: chg[(it.dataset, it.video_id)] if m == "change" else scores[m][(it.dataset, it.video_id)]  # noqa: E731

    has_unclean = {it.dataset for it in items if not it.clean}

    def group_of(it):
        g = [it.dataset] + ([f"pvsg/{it.source}"] if it.dataset == "pvsg" and it.source else [])
        if it.dataset in has_unclean and it.clean:  # without the clips that share a recording across roles
            g.append(f"{it.dataset}_clean")
        return g

    groups = sorted({g for it in items for g in group_of(it)})
    report = {"role": a.role, "videos": len(items), "models": models, "ap": {}, "photos": {}}
    lines = [f"# S8 offline evaluation on the {a.role} videos ({len(items)} videos)", ""]

    # 1. AP
    lines += ["## Per-second AP (uniform = share of positive seconds)", "",
              "| group | head | uniform | change | " + " | ".join(models) + " | " +
              " | ".join(f"{m} - change [95%]" for m in models) + " |",
              "|---|---|---|---|" + "---|" * (2 * len(models))]
    for g in groups:
        sel = [it for it in items if g in group_of(it)]
        for h, head in enumerate(HEADS):
            y = np.concatenate([it.y[:, h] for it in sel]) >= 0.5
            row = {"uniform": float(y.mean())}
            for m in methods:
                row[m] = average_precision(np.concatenate([get(m, it)[:, h] for it in sel]), y)
            diffs = {m: bootstrap_ap_diff(sel, [get(m, it) for it in sel], [chg[(it.dataset, it.video_id)] for it in sel], h)
                     for m in models}
            report["ap"].setdefault(g, {})[head] = {**row, "diff_vs_change": diffs}
            f = lambda v: "-" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.3f}"  # noqa: E731
            lines.append(f"| {g} | {head} | {f(row['uniform'])} | {f(row['change'])} | " +
                         " | ".join(f(row[m]) for m in models) + " | " +
                         " | ".join(f"{d['diff']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}]" for d in diffs.values()) + " |")
    lines.append("")

    # 2. photos
    acc = defaultdict(list)  # (group, method, budget) -> per relation
    for it in items:
        rels = labels[(it.dataset, it.video_id)]["relations"]
        rels = [r for r in rels if r[4] > r[3]]
        if not rels:
            continue
        dur = it.duration
        times = (np.arange(len(it.x)) + 0.5).tolist()
        for n in budgets:
            chosen = {"uniform": list(np.linspace(0.0, dur, n))}
            for m in methods:
                scan = {"times": times, "score": selection_score(get(m, it)).tolist()}
                chosen[m], _ = frames.plan_times_scores(scan, 0.0, dur, n)
            for m, ph in chosen.items():
                pm = photo_metrics(rels, ph)
                for g in group_of(it):
                    acc[(g, m, n)] += pm
    cols = ["M1_cover_all", "M1_cover_short", "M2_median_s", "M3_tiou0.3", "M3_tiou0.5", "M3_tiou0.7",
            "M4_short_tiou0.3", "M4_short_tiou0.5"]
    lines += ["## Photos (agent's planner, overview of the whole video)", "",
              "| group | photos | method | " + " | ".join(cols) + " |", "|---|---|---|" + "---|" * len(cols)]
    for g in groups:
        for n in budgets:
            for m in ["uniform"] + methods:
                s = summarize(acc.get((g, m, n), []))
                if not s:
                    continue
                report["photos"].setdefault(g, {}).setdefault(str(n), {})[m] = s
                lines.append(f"| {g} | {n} | {m} | " + " | ".join(
                    "-" if math.isnan(s[c]) else (f"{s[c]:.2f}" if c == "M2_median_s" else f"{100 * s[c]:.1f}") for c in cols) + " |")
    # 3. cross-dataset matrix: each model (rows) on each dataset (columns)
    mid = budgets[min(1, len(budgets) - 1)]
    ds_cols = sorted({it.dataset for it in items})
    lines += ["", f"## Cross-dataset matrix: boundary AP / best-case tIoU>=0.5 share at {mid} photos", "",
              "Rows = how the model was trained (only_X = X alone, without_X = all but X); columns = the "
              "dataset it is judged on. A transferable scorer keeps its numbers on datasets it never saw.", "",
              "| model | " + " | ".join(ds_cols) + " |", "|---|" + "---|" * len(ds_cols)]
    for m in ["change"] + list(models):
        cells = []
        for d in ds_cols:
            apv = report["ap"].get(d, {}).get("boundary", {}).get(m)
            ph = report["photos"].get(d, {}).get(str(mid), {}).get(m, {}).get("M3_tiou0.5")
            cells.append(("-" if apv is None or math.isnan(apv) else f"{apv:.3f}") + " / " +
                         ("-" if ph is None or math.isnan(ph) else f"{100 * ph:.1f}"))
        lines.append(f"| {m} | " + " | ".join(cells) + " |")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "eval.md").write_text("\n".join(lines) + "\n")
    (out / "eval.json").write_text(json.dumps(report, indent=1, default=float))
    print("\n".join(lines))
    print("saved", out / "eval.md")


if __name__ == "__main__":
    main()
