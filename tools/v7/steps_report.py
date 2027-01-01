#!/usr/bin/env python3
"""Write the version 7 results as readable files, ready to commit. No model calls.

For every 3rd video of the list (--full_every 3; plus --full_also) it writes the FULL record,
<out>/videos/<source>/<video_id>/steps.md: the change
map, the start (backbone frames, budget), EVERY look (why it was chosen, the windows, the frames
shown, what the agent reported for each frame, what it accepted, its next move), the NOTEBOOK
after every look, the final graph built by the code, and the score against the human labels
(subject / predicate / object match and time overlap for every human relation). It also copies the
small per-video files (harness_log.json with every notebook, trajectory.json with every prompt and
reply, scenegraph_raw.json, evaluation.json, relation_diagnostics.json, semantic_alignment.json,
video_info.json). For the other videos it keeps only the small score files (evaluation.json,
video_info.json, scenegraph_raw.json, relation_diagnostics.json). <out>/README.md has the totals,
the comparison table and one line per video.

  python -m tools.v7.steps_report --run output/dev7/v7 --ref output/dev5/base \\
      --videos scripts/v7_pilot40.txt --compare output/harness/compare7 --out results/v7_pilot40
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from videoseek.v7.agent import parse_reply  # noqa: E402

COPY = ["harness_log.json", "trajectory.json", "scenegraph_raw.json", "evaluation.json",
        "relation_diagnostics.json", "semantic_alignment.json", "video_info.json"]
SMALL = ["scenegraph_raw.json", "evaluation.json", "relation_diagnostics.json", "video_info.json"]
SECRET = re.compile(r"(nvapi-[A-Za-z0-9_\-]{10,}|sk-[A-Za-z0-9]{20,}|gsk_[A-Za-z0-9]{20,}|AIza[0-9A-Za-z_\-]{30,}|hf_[A-Za-z0-9]{30,})")


def load(p: Path, default=None):
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return default


def read_list(path):
    if not path:
        return None
    return {x.strip() for x in Path(path).read_text().splitlines() if x.strip() and not x.strip().startswith("#")}


def fmt_t(x):
    return f"{float(x):g}"


def spans_txt(sp):
    return ", ".join(f"{fmt_t(a)}-{fmt_t(b)}" if float(b) > float(a) else fmt_t(a) for a, b in sp) or "-"


def trip_txt(t, ents=None):
    if not isinstance(t, (list, tuple)) or len(t) < 3:
        return str(t)
    name = lambda e: f"{e} ({ents[e]['category']})" if ents and e in ents else str(e)  # noqa: E731
    return f"{name(t[0])} {t[1]} {name(t[2])}"


def cell(x):
    return str(x).replace("|", "/").replace("\n", " ")


def tiou(A, B):
    def merge(sp):
        out = []
        for a, b in sorted((float(a), float(b)) for a, b in sp if float(b) > float(a)):
            if out and a <= out[-1][1]:
                out[-1][1] = max(out[-1][1], b)
            else:
                out.append([a, b])
        return out
    A, B = merge(A), merge(B)
    inter = sum(max(0.0, min(a2, b2) - max(a1, b1)) for a1, a2 in A for b1, b2 in B)
    uni = sum(b - a for a, b in A) + sum(b - a for a, b in B) - inter
    return inter / uni if uni > 0 else 0.0


def score_table(vdir: Path):
    """Every human relation against the closest written relation (lenient words when the judge file exists)."""
    gts = [x["ground_truth"] for x in load(vdir / "relation_diagnostics.json", []) or []]
    raw = load(vdir / "scenegraph_raw.json", {}) or {}
    cat = {o.get("object_id"): str(o.get("category", "")) for o in raw.get("objects", []) if isinstance(o, dict)}
    preds = {}
    for r in raw.get("relations_seconds", []):
        if isinstance(r, list) and len(r) >= 4:
            preds.setdefault((cat.get(r[0], str(r[0])), re.sub(r"[_\-\s]+", " ", str(r[2])).strip().lower(),
                              cat.get(r[1], str(r[1]))), []).extend(r[3])
    al = {(x["element_type"], x["ground_truth"], x["prediction"]): x["class"]
          for x in load(vdir / "semantic_alignment.json", []) or [] if isinstance(x, dict)}
    lenient = bool(al)

    def mark(kind, g, p):
        if g == p:
            return "same"
        c = al.get((kind, g, p))
        return "close" if c and c != "mismatch" else "different"

    rows, used = [], set()
    for g in gts:
        gs, gp, go = g["subject"], re.sub(r"[_\-\s]+", " ", g["predicate"]).strip().lower(), g["object"]
        best = None
        for k, sp in preds.items():
            m = [mark("object", gs, k[0]), mark("predicate", gp, k[1]), mark("object", go, k[2])]
            if m[0] == "different" or (m[1] == "different" and m[2] == "different"):
                continue
            key = (sum(x != "different" for x in m), tiou(g["spans"], sp))
            if best is None or key > best[0]:
                best = (key, k, sp, m)
        if best is None:
            rows.append([f"{gs} **{gp}** {go}", spans_txt(g["spans"]), "(nothing close)", "", "", "", "", "", "no"])
            continue
        (_, t), k, sp, m = best
        ok = all(x != "different" for x in m) and t >= 0.5
        if ok:
            used.add(k)
        rows.append([f"{gs} **{gp}** {go}", spans_txt(g["spans"]), f"{k[0]} **{k[1]}** {k[2]}", spans_txt(sp),
                     m[0], m[1], m[2], f"{t:.2f}", "yes" if ok else "no"])
    extra = [(k, sp) for k, sp in preds.items() if k not in used]
    return rows, extra, lenient


def video_md(vdir: Path, source: str, ref_eval=None):
    hl = load(vdir / "harness_log.json", {}) or {}
    v7 = hl.get("v7") or {}
    traj = load(vdir / "trajectory.json", {}) or {}
    info = load(vdir / "video_info.json", {}) or {}
    ev = load(vdir / "evaluation.json", {}) or {}
    st = hl.get("settings") or {}
    steps = [s for s in traj.get("steps", []) if (s.get("action") or {}).get("function") in ("overview", "look")]
    vid = vdir.name
    L = []
    lr = (ev.get("lenient") or {}).get("0.5") or {}
    er = ev.get("0.5") or {}
    L.append(f"# Video {vid} ({source}, {info.get('duration', '?')} s): every step of version 7\n")
    L.append(f"**Looks used:** {len(v7.get('looks', []))} of {st.get('looks_max')}  |  "
             f"**frames:** {hl.get('frames_sent')} of {st.get('frames_max')}  |  "
             f"**model calls:** {info.get('total_model_calls')}  |  **finish:** {v7.get('finish_reason')}\n")
    if lr or er:
        L.append(f"**Score @ tIoU 0.5:** lenient words: recall {100 * lr.get('recall', 0):.1f}%, precision "
                 f"{100 * lr.get('precision', 0):.1f}%; exact words: recall {100 * er.get('recall', 0):.1f}%"
                 + (f"  |  **version 5 on this video:** lenient recall {100 * ref_eval['recall']:.1f}%, precision "
                    f"{100 * ref_eval['precision']:.1f}%" if ref_eval else "") + "\n")
    cm = v7.get("change_map") or {}
    L.append("## Step 1. The code measures the change (no model call)\n")
    L.append(f"- source: {cm.get('source')}")
    L.append(f"- strong peaks (s): {' '.join(fmt_t(x) for x in cm.get('strong', [])) or 'none'}")
    L.append(f"- weak peaks (s): {' '.join(fmt_t(x) for x in cm.get('weak', [])) or 'none'}")
    L.append(f"- quiet stretches: {', '.join(f'{fmt_t(a)}-{fmt_t(b)} s' for a, b in cm.get('quiet', [])) or 'none'}")
    L.append(f"- scene cuts (s): {' '.join(fmt_t(x) for x in cm.get('cuts', [])) or 'none'}\n")
    L.append("## Step 2. The code prepares the start\n")
    L.append(f"- backbone frames (s): {', '.join(fmt_t(x) for x in v7.get('backbone', []))}")
    L.append(f"- budget: {st.get('looks_max')} looks and {st.get('frames_max')} frames ({st.get('frame_budget_rule')}); "
             f"at most {st.get('max_frames_per_look')} frames and {st.get('max_windows_per_look')} windows per look")
    L.append("- notebook: empty\n")

    ents = {}
    for i, lk in enumerate(v7.get("looks", [])):
        stp = steps[i] if i < len(steps) else {}
        reply = parse_reply(stp.get("vlm_reply_full") or "") or {}
        snap = lk.get("notebook_after") or {}
        ents = snap.get("entities") or ents
        L.append(f"## Look {lk['look']} ({lk['kind']})\n")
        L.append(f"**Why this look:** {lk.get('why_chosen') or '-'}\n")
        if lk.get("windows"):
            L.append("| Window | Time (s) | Frames | Question | Asked for |")
            L.append("|---|---|---|---|---|")
            for w in lk["windows"]:
                rq = w.get("requested") or {}
                L.append(f"| {w['label']} | {fmt_t(w['start'])}-{fmt_t(w['end'])} | {w['frames']} | {cell(w.get('question') or '-')} | "
                         f"{cell(rq.get('start'))}-{cell(rq.get('end'))} s, {cell(rq.get('frames'))} frames |")
            notes = (lk["windows"][0].get("notes") or []) if lk["windows"] else []
            if notes:
                L.append(f"\n*Budget notes:* {'; '.join(notes)}")
            L.append("")
        L.append(f"**Frames shown ({lk.get('num_frames')}):** {', '.join(fmt_t(x) for x in lk.get('frame_times', []))} s  "
                 f"(reported back: {lk.get('frames_reported')}; reply parsed: {lk.get('parse_ok')}"
                 f"{'; repaired once' if lk.get('repaired') else ''})\n")
        if lk.get("new_entities"):
            L.append("**New entities:** " + "; ".join(f"{e.get('id')} = {e.get('category')}" + (f" ({e.get('looks')})" if e.get('looks') else "")
                                                     for e in lk["new_entities"] if isinstance(e, dict)) + "\n")
        frames = reply.get("frames") or []
        if frames:
            L.append("**What the agent reported for each frame:**\n")
            L.append("| t (s) | Visible | States | Actions | Unclear |")
            L.append("|---|---|---|---|---|")
            for fr in frames:
                if not isinstance(fr, dict):
                    continue
                L.append(f"| {cell(fr.get('t'))} | {cell(' '.join(fr.get('visible') or []))} | "
                         f"{cell('; '.join(trip_txt(t) for t in fr.get('states') or [])) or '-'} | "
                         f"{cell('; '.join(trip_txt(t) for t in fr.get('actions') or [])) or '-'} | "
                         f"{cell('; '.join(trip_txt(t) for t in fr.get('unclear') or [])) or '-'} |")
            L.append("")
        if lk.get("accept"):
            L.append("**Accepted without looking again:** " + "; ".join(f"{a.get('id')}: {a.get('why')}" for a in lk["accept"] if isinstance(a, dict)) + "\n")
        nxt = lk.get("next") or {}
        L.append(f"**Next move:** {nxt.get('action') or '(none)'}: {nxt.get('why') or '-'}\n")
        L.append(f"**Notebook after look {lk['look']}:**\n")
        rels = snap.get("relations") or []
        if rels:
            L.append("| ID | Relation | Kind | Frames where seen | Pieces: span (status) |")
            L.append("|---|---|---|---|---|")
            for r in rels:
                ps = r.get("pieces") or []
                seen = "; ".join(", ".join(fmt_t(x) for x in p.get("frames_yes", [])) for p in ps)
                pieces = "; ".join(f"{fmt_t(p['start'])}-{fmt_t(p['end'])} ({p['status']})" for p in ps)
                acc = f" ACCEPTED: {r['accepted']}" if r.get("accepted") else ""
                L.append(f"| {r['id']} | {cell(trip_txt([r['subject'], r['predicate'], r['object']], ents))} | {r['kind']} | "
                         f"{cell(seen) or '-'} | {cell(pieces) or '-'}{cell(acc)} |")
        else:
            L.append("(nothing reported)")
        op = snap.get("open") or []
        L.append("\n**Still open:** " + ("; ".join(f"{o['id']} {fmt_t(o['first'])}-{fmt_t(o['last'])} s ({o['status']})" for o in op) or "nothing"))
        b = lk.get("budget_after") or {}
        L.append(f"\n**Budget after:** {b.get('looks_left')} look(s) and {b.get('frames_left')} frame(s) left\n")

    raw = load(vdir / "scenegraph_raw.json", {}) or {}
    cat = {o.get("object_id"): o.get("category") for o in raw.get("objects", []) if isinstance(o, dict)}
    L.append("## The code builds the scene graph (rules 1-3)\n")
    L.append("| Relation | Time spans (s) |")
    L.append("|---|---|")
    for r in raw.get("relations_seconds", []):
        if isinstance(r, list) and len(r) >= 4:
            L.append(f"| {cat.get(r[0], r[0])} **{r[2]}** {cat.get(r[1], r[1])} | {spans_txt(r[3])} |")
    rows, extra, lenient = score_table(vdir)
    L.append(f"\n## Score against the human labels (tIoU 0.5, {'lenient words from the judge' if lenient else 'exact words; lenient judge file not found'})\n")
    if rows:
        L.append("| Human relation | Human time (s) | Closest written relation | Written time (s) | Subject | Predicate | Object | tIoU | Right |")
        L.append("|---|---|---|---|---|---|---|---|---|")
        for r in rows:
            L.append("| " + " | ".join(cell(x) for x in r) + " |")
        L.append(f"\n**Right: {sum(r[-1] == 'yes' for r in rows)} of {len(rows)}.** Written but matching no human relation ({len(extra)}): "
                 + ("; ".join(f"{k[0]} {k[1]} {k[2]} ({spans_txt(sp)})" for k, sp in extra[:40]) or "none"))
    else:
        L.append("(no human labels found for this video)")
    if v7.get("dropped"):
        L.append(f"\n*Reported items the code could not use: {len(v7['dropped'])} (see harness_log.json -> v7 -> dropped).*")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="the version 7 run folder (for example output/dev7/v7)")
    ap.add_argument("--ref", default=None, help="a run to show next to it, video by video (for example output/dev5/base)")
    ap.add_argument("--videos", default=None, help="only these video ids (text file, one per line)")
    ap.add_argument("--compare", default=None, help="a compare_runs output folder whose results.md is copied into the README")
    ap.add_argument("--out", required=True, help="where to write (for example results/v7_pilot40)")
    ap.add_argument("--full_every", type=int, default=3, help="full record (steps.md, every prompt, reply and notebook) for every Nth video of the list: the 1st, (N+1)th, ... (default 3; 1 = all)")
    ap.add_argument("--full_also", default="", help="comma-separated video ids that always get the full record")
    a = ap.parse_args()
    run, out = Path(a.run), Path(a.out)
    only = read_list(a.videos)
    order = ([x.strip() for x in Path(a.videos).read_text().splitlines() if x.strip() and not x.strip().startswith("#")]
             if a.videos else None)
    out.mkdir(parents=True, exist_ok=True)
    rows, tot = [], {"v7": [], "ref": []}
    vdirs = [p.parent for p in run.glob("*/*/harness_log.json")]
    vdirs = [v for v in vdirs if (not only or v.name in only) and (load(v / "harness_log.json", {}) or {}).get("v7")]
    pos = {v: i for i, v in enumerate(order)} if order else {}
    vdirs.sort(key=lambda v: (pos.get(v.name, 10 ** 6), v.parent.name, v.name))
    every = max(1, int(a.full_every))
    also = {x.strip() for x in a.full_also.split(",") if x.strip()}
    full = {v.name for i, v in enumerate(vdirs) if i % every == 0} | also
    for vdir in vdirs:
        source = vdir.parent.name
        ref_eval = None
        if a.ref:
            re_ = load(Path(a.ref) / source / vdir.name / "evaluation.json", {}) or {}
            ref_eval = (re_.get("lenient") or {}).get("0.5")
        dest = out / "videos" / source / vdir.name
        dest.mkdir(parents=True, exist_ok=True)
        is_full = vdir.name in full
        if is_full:
            (dest / "steps.md").write_text(video_md(vdir, source, ref_eval), encoding="utf-8")
        for f in (COPY if is_full else SMALL):
            if (vdir / f).is_file():
                shutil.copy2(vdir / f, dest / f)
        ev = (load(vdir / "evaluation.json", {}) or {}).get("lenient", {}).get("0.5") or {}
        info = load(vdir / "video_info.json", {}) or {}
        hl = load(vdir / "harness_log.json", {}) or {}
        rows.append((source, vdir.name, info.get("duration"), len(hl["v7"].get("looks", [])), hl.get("frames_sent"),
                     info.get("total_model_calls"), ev, ref_eval, hl["v7"].get("finish_reason"), is_full))
        if ev:
            tot["v7"].append(ev)
        if ref_eval:
            tot["ref"].append(ref_eval)

    mean = lambda xs, k: 100 * sum(x.get(k, 0) for x in xs) / len(xs) if xs else float("nan")  # noqa: E731
    cfg = load(run / "config_used.json", {}) or {}
    ri = load(run / "run_info.json", {}) or {}
    R = ["# Version 7 pilot: results and every step\n",
         "Version 7 is the informed agent: code measures the change in the video (change map), keeps a notebook "
         "of what every frame showed and counts the budget; the agent, in ONE call per look, sees the frames and "
         "decides the next look; code builds the scene graph from the notebook (docs/HARNESS_RUNBOOK.md, part \"Version 7\").\n",
         f"- run folder: `{run}`; code: `{ri.get('git_commit', '?')}` (dirty: {ri.get('git_dirty')}); model: {cfg.get('model_name')}",
         f"- looks per video: {cfg.get('v7_looks')}; frame budget: {cfg.get('v7_frame_budget')}; at most {cfg.get('v7_max_frames_per_look')} frames per look",
         f"- videos: {len(rows)}" + (f" (list: `{a.videos}`)" if a.videos else ""), ""]
    R.append("## Totals (per-video averages, lenient words, tIoU 0.5)\n")
    R.append("| Run | Videos | Recall | Precision | Model calls | Frames |")
    R.append("|---|---|---|---|---|---|")
    calls = [r[5] for r in rows if r[5] is not None]
    frames = [r[4] for r in rows if r[4] is not None]
    R.append(f"| version 7 | {len(tot['v7'])} | {mean(tot['v7'], 'recall'):.1f} | {mean(tot['v7'], 'precision'):.1f} | "
             f"{sum(calls) / max(len(calls), 1):.2f} | {sum(frames) / max(len(frames), 1):.1f} |")
    if a.ref:
        R.append(f"| reference ({a.ref}) | {len(tot['ref'])} | {mean(tot['ref'], 'recall'):.1f} | {mean(tot['ref'], 'precision'):.1f} | - | - |")
    if a.compare and (Path(a.compare) / "results.md").is_file():
        R += ["", "## Comparison (tools/harness/compare_runs.py, the version 5 rule)\n", (Path(a.compare) / "results.md").read_text()]
    R += ["", f"## Every video ({len(full & {r[1] for r in rows})} with the full record: click the name for every step: "
          "change map, each look with its questions, what the agent saw in each frame, each notebook, the graph, the score)\n",
          "| Source | Video | Length (s) | Looks | Frames | Calls | V7 recall | V7 precision | Reference recall | Finish |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for s, v, d, lks, fr, c, ev, rf, fin, isf in rows:
        ref_r = "%.1f" % (100 * rf.get("recall", 0)) if rf else "-"
        name = f"[{v}](videos/{s}/{v}/steps.md)" if isf else f"{v} (scores only)"
        R.append(f"| {s} | {name} | {d} | {lks} | {fr} | {c} | "
                 f"{100 * ev.get('recall', 0):.1f} | {100 * ev.get('precision', 0):.1f} | {ref_r} | {cell(fin)} |")
    R += ["", f"Full record = one video in every {every} of the list (the 1st, then every {every}th after it)" + (f" plus {', '.join(sorted(also))}" if also else "")
          + ": steps.md, harness_log.json (every notebook), trajectory.json (every prompt, question and reply), "
          "scenegraph_raw.json, evaluation.json, relation_diagnostics.json, semantic_alignment.json, video_info.json. "
          "The other videos keep evaluation.json, video_info.json, scenegraph_raw.json and relation_diagnostics.json."]
    (out / "README.md").write_text("\n".join(R) + "\n", encoding="utf-8")
    for f in ("run_info.json", "config_used.json", "metrics_report.json"):
        if (run / f).is_file():
            shutil.copy2(run / f, out / f)
    bad = [str(p) for p in out.rglob("*") if p.is_file() and SECRET.search(p.read_text(errors="ignore"))]
    if bad:
        raise SystemExit(f"STOP: something that looks like an API key is in {bad[:3]}; nothing should be committed.")
    print(f"wrote {out}/README.md and {len(rows)} video folders, {sum(r[-1] for r in rows)} with the full record (no keys found)")


if __name__ == "__main__":
    main()
