#!/usr/bin/env python3
"""Compare harness runs against a reference run. No model calls.

Needs, in every run folder, metrics_report.json (report_metrics.py) and per video
relation_diagnostics.json, scenegraph_raw.json and semantic_alignment.json (score_parallel.py).

Outputs (in --out):
  results.md / results.csv : one row per run:
      - strict and lenient Triplet R@0.5 and precision (per-video averages, as report_metrics.py)
      - F1 per video (lenient @0.5), with the paired difference vs the reference
      - flip test (lenient @0.5): human relations that BECAME RIGHT and BECAME WRONG vs the
        reference, and the sign-test p-value (how likely that split is by luck alone)
      - wrong guesses per video (written relations that match no human relation), with the
        paired difference
      - frames, model calls, focus use, S4 checks, never-seen-together removals
      - version 5 split (lenient labels, one-to-one matching, totals over all videos, tIoU
        0.1 / 0.3 / 0.5): ACTION precision, recall and F1 (both must be high), and SPATIAL recall
        (spatial precision is shown but not used: the human labels miss many true spatial
        relations, so a "wrong" spatial guess is often right). Spatial words:
        videoseek/harness/relation_kinds.py.
  decision, --rule v5 (default, version 5 rule, docs/HARNESS_V2_PLAN.md part "Version 5"):
      KEEP when  action F1 @0.5 is higher with its 95% interval above 0
            AND  more human relations became right than wrong, beyond luck (sign test p < 0.05)
            AND  spatial recall @0.5 is not lower (its interval reaches 0 or above)
            AND  the same call budget as below.
  --rule f1 (version 4 rule):
      KEEP when  F1 per video is higher with its 95% interval above 0
            AND  more human relations became right than wrong, beyond luck (sign test p < 0.05)
            AND  wrong guesses per video did not go up (their interval reaches 0 or below)
            AND  model calls rise by at most --max_extra_calls per video (default 2), or the F1
                 gain is at least --points_per_extra_call (default 1) points per extra call
      --rule recall: the earlier version 3 rule (lenient recall interval above 0, strict recall
      and precision not significantly lower, same call budget on lenient recall).
      Compare "ref2" against "ref" first: that is the luck level.
  frontier.png             : F1 (or lenient recall) per run in run order, kept runs joined
  recall_vs_frames.png     : lenient recall vs frames sent per video

Example:
  python -m tools.harness.compare_runs --reference output/dev4/base \\
      --runs output/dev4/s1_static output/dev4/s9_frames2s --out output/harness/compare4_switches
"""
import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

ONLY = None  # --videos: compare on this subset only (for example the clean PVSG val)


def keep(vid) -> bool:
    return ONLY is None or vid in ONLY


def read_video_list(spec):
    """FILE (JSON list, or text, one id per line) or FILE:KEY (a key of a JSON dict, e.g. the S8
    split's lists.json or frozen.json -> "pvsg.test_clean")."""
    path, key = (spec.rsplit(":", 1) + [None])[:2] if ":" in spec and not Path(spec).is_file() else (spec, None)
    text = Path(path).read_text()
    if key:
        d = json.loads(text)
        d = d.get("subsets", d)
        return set(d[key])
    try:
        return set(json.loads(text))
    except json.JSONDecodeError:
        return {x.strip() for x in text.splitlines() if x.strip() and not x.strip().startswith("#")}


def per_video(run: Path, criterion: str, tiou=0.5):
    rep = run / "metrics_report.json"
    if not rep.is_file():
        sys.exit(f"{rep} missing: run  python report_metrics.py --pred_dir {run} --gt_file <PVSG json>  first")
    m = json.loads(rep.read_text())
    out = {}
    for vid, v in m["per_video"].items():
        if not keep(vid):
            continue
        for r in v["rows"]:
            if r["criterion"] == criterion and abs(float(r["tiou"]) - tiou) < 1e-6:
                npred = v["meta"].get("pred_relations") or 0
                rec = r["triplet_recall"] or 0.0
                prec = (r["triplet_matched"] / npred) if npred else 0.0
                out[vid] = {"recall": rec, "matched": r["triplet_matched"], "precision": prec,
                            "f1": (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0}
    return out


def relation_status(run: Path, tiou=0.5):
    """{video: {"status": ["R"/"X" per human relation], "wrong": n, "pred": n}} (lenient labels).

    "R" = some written relation has the same labels (as the judge accepted them) and time overlap
    >= tiou. A written relation is a wrong guess when it matches no human relation that way."""
    import report_metrics as RM
    out = {}
    for diag in sorted(run.glob("*/*/relation_diagnostics.json")):
        vd = diag.parent
        if not keep(vd.name):
            continue
        gts = []
        for x in json.loads(diag.read_text()):
            g = x["ground_truth"]
            gts.append((str(g["subject"]).lower(), RM._norm_predicate(g["predicate"]), str(g["object"]).lower(),
                        [tuple(s) for s in g["spans"]]))
        raw = vd / "scenegraph_raw.json"
        pred = RM._normalize_graph(json.loads(raw.read_text())) if raw.is_file() else []
        al = RM.load_alignment(vd) or {}

        def ok(kind, a, b):
            return al.get((kind, a, b), "mismatch") != "mismatch"

        def match(g, p):
            return ok("object", g[0], p[0]) and ok("predicate", g[1], p[1]) and ok("object", g[2], p[2]) \
                and RM.compute_tiou(g[3], p[3]) >= tiou

        status = ["R" if any(match(g, p) for p in pred) else "X" for g in gts]
        wrong = sum(1 for p in pred if not any(match(g, p) for g in gts))
        out[vd.name] = {"status": status, "wrong": wrong, "pred": len(pred)}
    return out


TIOUS = (0.1, 0.3, 0.5)


def _one_to_one(gts, preds, label_ok, tiou):
    """Maximum one-to-one matching (augmenting paths), like report_metrics.py. pred index -> gt index."""
    import report_metrics as RM
    adj = {}
    for gi, g in enumerate(gts):
        hits = []
        for pi, p in enumerate(preds):
            if label_ok(g, p):
                t = RM.compute_tiou(g[3], p[3])
                if t >= tiou:
                    hits.append((t, pi))
        adj[gi] = [pi for _, pi in sorted(hits, reverse=True)]
    p2g = {}

    def assign(gi, seen):
        for pi in adj[gi]:
            if pi in seen:
                continue
            seen.add(pi)
            if pi not in p2g or assign(p2g[pi], seen):
                p2g[pi] = gi
                return True
        return False

    for gi in range(len(gts)):
        assign(gi, set())
    return p2g


def kind_counts(run: Path):
    """{video: {tiou: {"action": [matched_gt, gt, matched_pred, pred], "spatial": [...]}}} (lenient labels)."""
    import report_metrics as RM
    from videoseek.harness.relation_kinds import kind
    out = {}
    for diag in sorted(run.glob("*/*/relation_diagnostics.json")):
        vd = diag.parent
        if not keep(vd.name):
            continue
        gts = []
        for x in json.loads(diag.read_text()):
            g = x["ground_truth"]
            gts.append((str(g["subject"]).lower(), RM._norm_predicate(g["predicate"]), str(g["object"]).lower(),
                        [tuple(s) for s in g["spans"]]))
        raw = vd / "scenegraph_raw.json"
        pred = RM._normalize_graph(json.loads(raw.read_text())) if raw.is_file() else []
        al = RM.load_alignment(vd) or {}

        def ok(kind_, a, b):
            return al.get((kind_, a, b), "mismatch") != "mismatch"

        def label_ok(g, p):
            return ok("object", g[0], p[0]) and ok("predicate", g[1], p[1]) and ok("object", g[2], p[2])

        res = {}
        for t in TIOUS:
            p2g = _one_to_one(gts, pred, label_ok, t)
            gt_hit = set(p2g.values())
            c = {"action": [0, 0, 0, 0], "spatial": [0, 0, 0, 0]}
            for gi, g in enumerate(gts):
                c[kind(g[1])][1] += 1
                c[kind(g[1])][0] += int(gi in gt_hit)
            for pi, p in enumerate(pred):
                c[kind(p[1])][3] += 1
                c[kind(p[1])][2] += int(pi in p2g)
            res[t] = c
        out[vd.name] = res
    return out


def kind_scores(counts: dict, vids, t, k):
    """Totals over the videos: (precision, recall, F1) in %."""
    mg = g = mp = p = 0
    for v in vids:
        c = counts[v][t][k]
        mg, g, mp, p = mg + c[0], g + c[1], mp + c[2], p + c[3]
    P = 100.0 * mp / p if p else 0.0
    R = 100.0 * mg / g if g else 0.0
    return P, R, (2 * P * R / (P + R) if P + R else 0.0)


def paired_kind(ref_c, new_c, t, k, idx, n_boot=5000, seed=0):
    """Paired bootstrap over videos of the difference in totals. idx: 0 = precision, 1 = recall, 2 = F1."""
    vids = sorted(set(ref_c) & set(new_c))
    if not vids:
        return None
    rng = np.random.default_rng(seed)
    base = kind_scores(new_c, vids, t, k)[idx] - kind_scores(ref_c, vids, t, k)[idx]
    boots = []
    for _ in range(n_boot):
        pick = [vids[i] for i in rng.integers(0, len(vids), size=len(vids))]
        boots.append(kind_scores(new_c, pick, t, k)[idx] - kind_scores(ref_c, pick, t, k)[idx])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"videos": len(vids), "diff": base, "lo": lo, "hi": hi}


def sign_p(b, c):
    """Two-sided sign test: chance of a split at least this uneven if each flip were a coin toss."""
    n = b + c
    if n == 0:
        return 1.0
    k = max(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k, n + 1)) / 2 ** n)


def flips(ref_st, new_st):
    up = down = 0
    for v in set(ref_st) & set(new_st):
        a, b = ref_st[v]["status"], new_st[v]["status"]
        if len(a) != len(b):
            continue
        up += sum(1 for x, y in zip(a, b) if x != "R" and y == "R")
        down += sum(1 for x, y in zip(a, b) if x == "R" and y != "R")
    return up, down, sign_p(up, down)


def run_logs(run: Path):
    """Per-video frames, model calls, focus use, S4 checks and never-seen-together removals."""
    frames, calls, focus, removed, steps, checks = [], [], [], [], [], []
    for traj in run.glob("*/*/trajectory.json"):
        if not keep(traj.parent.name):
            continue
        t = json.loads(traj.read_text())
        st = t.get("steps", [])
        steps.append(len(st))
        f = c = fo = 0
        for s in st:
            ex = s.get("extra") or s  # saved trajectories keep the step details at the top level
            f += int(ex.get("num_frames") or 0)
            c += len(ex.get("model_calls") or [])
            act = s.get("action") or {}
            name = act.get("function", act.get("function_name")) if isinstance(act, dict) else None
            fo += int(name == "focus" and not ex.get("harness_refused"))
        frames.append(f)
        calls.append(c)
        focus.append(fo)
        h = traj.parent / "harness_log.json"
        if h.is_file():
            hl = json.loads(h.read_text())
            post = hl.get("post") or {}
            checks.append(len(post.get("focus_checks") or []))
            removed.append(len(post.get("never_seen_together") or []))
            frames[-1] += int(hl.get("frames_sent_focus_checks") or 0)
    mean = lambda x: round(float(np.mean(x)), 2) if x else None  # noqa: E731
    return {"frames": mean(frames), "model_calls": mean(calls), "focus": mean(focus), "steps": mean(steps),
            "seen_removed": mean(removed), "focus_checks": mean(checks), "videos_logged": len(frames)}


def paired(ref: dict, new: dict, key="recall", n_boot=10000, seed=0, scale=100.0):
    vids = sorted(set(ref) & set(new))
    if not vids:
        return None
    d = np.array([new[v][key] - ref[v][key] for v in vids], dtype=float)
    rng = np.random.default_rng(seed)
    boots = d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"videos": len(vids), "diff": scale * d.mean(), "lo": scale * lo, "hi": scale * hi}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference", required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", default="output/harness/compare")
    ap.add_argument("--rule", default="v5", choices=["v5", "f1", "recall"],
                    help="v5 = version 5 rule (default: action F1 up, flips beyond luck, spatial recall not lower); f1 = version 4 rule; recall = version 3 rule")
    ap.add_argument("--max_extra_calls", type=float, default=2.0,
                    help="KEEP needs model calls per video <= reference + this ...")
    ap.add_argument("--points_per_extra_call", type=float, default=1.0,
                    help="... or at least this many points (F1, or lenient recall with --rule recall) per extra call")
    ap.add_argument("--videos", default=None,
                    help="compare on these videos only: FILE (JSON list or one id per line) or FILE:KEY, for example "
                         "s8_out/splits/frozen.json:pvsg.test_clean (PVSG val without the clips sharing an Ego4D recording)")
    args = ap.parse_args()
    global ONLY
    if args.videos:
        ONLY = read_video_list(args.videos)
        print(f"comparing on {len(ONLY)} videos from {args.videos}")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    ref = Path(args.reference)
    R = {c: per_video(ref, c) for c in ("strict", "lenient")}
    ref_logs = run_logs(ref)
    ref_st = relation_status(ref)
    ref_kc = kind_counts(ref)
    fmt = lambda p, nd=1: f"{p['diff']:+.{nd}f} [{p['lo']:+.{nd}f}, {p['hi']:+.{nd}f}]" if p else None  # noqa: E731
    mean_pct = lambda d, k: round(100 * np.mean([d[v][k] for v in d]), 1) if d else None  # noqa: E731
    rows = []
    kind_rows = {}
    all_runs = [ref] + [Path(r) for r in args.runs]
    names = [r.name for r in all_runs]

    def label(run):  # folder name, or parent/name when two runs share a name
        return run.name if names.count(run.name) == 1 else f"{run.parent.name}/{run.name}"

    for run in all_runs:
        S, L = per_video(run, "strict"), per_video(run, "lenient")
        st = ref_st if run == ref else relation_status(run)
        kc = ref_kc if run == ref else kind_counts(run)
        kv = sorted(kc)
        for t in TIOUS:
            aP, aR, aF = kind_scores(kc, kv, t, "action")
            sP, sR, _ = kind_scores(kc, kv, t, "spatial")
            row_kind = {f"action_P@{t}": round(aP, 1), f"action_R@{t}": round(aR, 1), f"action_F1@{t}": round(aF, 1),
                        f"spatial_R@{t}": round(sR, 1), f"spatial_P@{t}": round(sP, 1)}
            kind_rows.setdefault(label(run), {}).update(row_kind)
        common = sorted(set(S) & set(R["strict"]))
        row = {"run": label(run), "videos": len(S),
               "strict_R@0.5": mean_pct(S, "recall"), "lenient_R@0.5": mean_pct(L, "recall"),
               "strict_precision": mean_pct(S, "precision"), "lenient_precision": mean_pct(L, "precision"),
               "F1": mean_pct(L, "f1"),
               "wrong_guesses": round(float(np.mean([x["wrong"] for x in st.values()])), 1) if st else None,
               "written": round(float(np.mean([x["pred"] for x in st.values()])), 1) if st else None}
        row.update(kind_rows[label(run)])
        row.update(run_logs(run) if run != ref else ref_logs)
        if run != ref:
            pl, ps = paired(R["lenient"], L), paired(R["strict"], S)
            pps, ppl = paired(R["strict"], S, key="precision"), paired(R["lenient"], L, key="precision")
            pf = paired(R["lenient"], L, key="f1")
            pw = paired(ref_st, st, key="wrong", scale=1.0)
            up, down, p = flips(ref_st, st)
            row["lenient_diff"], row["strict_diff"] = fmt(pl), fmt(ps)
            row["precision_diff_strict"], row["precision_diff_lenient"] = fmt(pps), fmt(ppl)
            row["F1_diff"] = fmt(pf)
            row["wrong_guesses_diff"] = fmt(pw)
            row["became_right"], row["became_wrong"], row["flip_p"] = up, down, float(f"{p:.2g}")
            row["flips"] = f"+{up} / -{down} (p={p:.2g})"
            extra = None
            if row.get("model_calls") is not None and ref_logs.get("model_calls") is not None:
                extra = round(row["model_calls"] - ref_logs["model_calls"], 2)
            row["extra_calls"] = extra
            paf = paired_kind(ref_kc, kc, 0.5, "action", 2)
            psr = paired_kind(ref_kc, kc, 0.5, "spatial", 1)
            row["action_F1_diff"] = fmt(paf)
            row["spatial_R_diff"] = fmt(psr)
            reasons = []
            if args.rule == "v5":
                if not (paf and paf["lo"] > 0):
                    reasons.append("action F1 interval not above 0")
                if not (up > down and p < 0.05):
                    reasons.append("flips not beyond luck")
                if psr and psr["hi"] < 0:
                    reasons.append("spatial recall lower")
                gain = paf["diff"] if paf else 0.0
            elif args.rule == "f1":
                if not (pf and pf["lo"] > 0):
                    reasons.append("F1 interval not above 0")
                if not (up > down and p < 0.05):
                    reasons.append("flips not beyond luck")
                if pw and pw["lo"] > 0:
                    reasons.append("more wrong guesses")
                gain = pf["diff"] if pf else 0.0
            else:
                if not (pl and pl["lo"] > 0):
                    reasons.append("lenient interval not above 0")
                if not (ps and ps["hi"] >= 0):
                    reasons.append("strict recall lower")
                if not (pps and pps["hi"] >= 0) or not (ppl and ppl["hi"] >= 0):
                    reasons.append("precision lower")
                gain = pl["diff"] if pl else 0.0
            if extra is not None and extra > args.max_extra_calls and gain < args.points_per_extra_call * extra:
                reasons.append(f"+{extra} calls per video")
            row["decision"] = "KEEP" if not reasons else "DROP"
            row["why"] = "; ".join(reasons)
            row["paired_videos"] = len(common)
        else:
            row["decision"] = "reference"
        rows.append(row)

    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(out / "results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    show = ["run", "videos", "action_P@0.5", "action_R@0.5", "action_F1@0.5", "action_F1_diff",
            "spatial_R@0.5", "spatial_R_diff", "spatial_P@0.5", "F1", "F1_diff", "flips", "wrong_guesses", "wrong_guesses_diff", "written",
            "lenient_R@0.5", "lenient_diff", "strict_R@0.5", "strict_diff", "lenient_precision", "precision_diff_lenient",
            "strict_precision", "precision_diff_strict", "model_calls", "extra_calls", "frames", "focus", "focus_checks",
            "seen_removed", "decision", "why"]
    md = ["| " + " | ".join(show) + " |", "|" + "---|" * len(show)]
    md += ["| " + " | ".join("" if r.get(k) is None else str(r.get(k)) for k in show) + " |" for r in rows]
    rule_txt = ("KEEP (rule v5) = action F1 @0.5 up with its interval above 0, more relations became right than "
                "wrong beyond luck (p < 0.05), spatial recall @0.5 not lower, " if args.rule == "v5" else
                "KEEP (rule f1) = F1 per video up with its interval above 0, more relations became right than wrong "
                "beyond luck (p < 0.05), wrong guesses not up, " if args.rule == "f1" else
                "KEEP (rule recall) = lenient interval above 0, strict recall and precision not significantly lower, ")
    (out / "results.md").write_text("\n".join(md) + "\n\nDiffs are paired over the same videos, 95% bootstrap interval. "
                                    + rule_txt + f"at most +{args.max_extra_calls:g} calls per video, or >= "
                                    f"{args.points_per_extra_call:g} point per extra call.\n")
    kmd = ["", "Action / spatial split at every tIoU (lenient labels, totals over the videos):", "",
           "| run | " + " | ".join(f"action P/R/F1 @{t}" for t in TIOUS) + " | " + " | ".join(f"spatial R (P) @{t}" for t in TIOUS) + " |",
           "|---|" + "---|" * (2 * len(TIOUS))]
    for r in rows:
        kr = kind_rows[r["run"]]
        kmd.append(f"| {r['run']} | " + " | ".join(f"{kr[f'action_P@{t}']}/{kr[f'action_R@{t}']}/{kr[f'action_F1@{t}']}" for t in TIOUS)
                   + " | " + " | ".join(f"{kr[f'spatial_R@{t}']} ({kr[f'spatial_P@{t}']})" for t in TIOUS) + " |")
    with open(out / "results.md", "a") as f:
        f.write("\n".join(kmd) + "\n")
    print("\n".join(md + kmd))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        ykey = {"v5": "action_F1@0.5", "f1": "F1"}.get(args.rule, "lenient_R@0.5")
        names = [r["run"] for r in rows]
        y = [r[ykey] or 0 for r in rows]
        fig, ax = plt.subplots(figsize=(max(5, 0.9 * len(rows)), 3.2))
        ax.scatter(range(len(rows)), y, c=["#2a6" if r["decision"] in ("KEEP", "reference") else "#999" for r in rows])
        best, fx, fy = -1, [], []
        for i, (r, v) in enumerate(zip(rows, y)):
            if r["decision"] in ("KEEP", "reference") and v > best:
                best = v
                fx.append(i)
                fy.append(v)
        ax.step(fx, fy, where="post", color="#2a6")
        ax.set_xticks(range(len(rows)))
        ax.set_xticklabels(names, rotation=30, ha="right", fontsize=7)
        ax.set_ylabel(f"{ykey} (%)")
        ax.set_title("Frontier (green = kept)")
        fig.tight_layout()
        fig.savefig(out / "frontier.png", dpi=150)
        fig, ax = plt.subplots(figsize=(4.5, 3.2))
        for r in rows:
            if r.get("frames") is not None:
                ax.scatter(r["frames"], r["lenient_R@0.5"] or 0)
                ax.annotate(r["run"], (r["frames"], r["lenient_R@0.5"] or 0), fontsize=6)
        ax.set_xlabel("frames sent per video")
        ax.set_ylabel("lenient Triplet R@0.5 (%)")
        fig.tight_layout()
        fig.savefig(out / "recall_vs_frames.png", dpi=150)
    except ImportError:
        print("matplotlib not installed: plots skipped")
    print("saved", out)


if __name__ == "__main__":
    main()
