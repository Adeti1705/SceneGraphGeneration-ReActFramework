#!/usr/bin/env python3
"""Step 3: human (or machine) relations of every video, in SECONDS, in one file. No model calls.

Reads each dataset's own annotation files for the videos of manifest_final.csv (roles s8_train,
tune, test) and writes labels.jsonl, one line per video:
  {"dataset", "video_id", "role", "source", "duration",
   "relations": [[subject, predicate, object, start_s, end_s], ...]}

Time units (the same conversion as the agent's scorers):
  pvsg  : PVSG dataset.json, frame spans at meta fps, END INCLUSIVE -> start/fps, (end+1)/fps
  vidor : annotation/{training,validation}/FFFF/VVVV.json, begin_fid/end_fid at the video fps,
          END EXCLUSIVE -> begin/fps, end/fps
  vidvrd: {train,test}/<id>.json, same as VidOR
  epic  : EPIC_100_train.csv / EPIC_100_validation.csv, start_timestamp / stop_timestamp
          (HH:MM:SS.ff); subject "person", predicate = verb, object = noun; durations from
          EPIC_100_video_info.csv when present
  svg2test: Aditi's datasets/svg2test_gt.json (the PVSG layout: frame spans at meta fps, end
          inclusive) can be given directly to --svg2test_labels
  svg2, svg2test: or JSON lines (--svg2_labels, --svg2test_labels), one video per line, seconds:
          {"video_id": ..., "duration": ..., "relations": [[s, p, o, start, end], ...]}
          (or "relations": [{"subject", "predicate", "object", "start", "end"}, ...]).
          The SVG2 release may use other keys: convert it to this once (it is not checked here).

Per-second targets (built from these lines by targets(), used by train.py and evaluate.py),
second i = the time t_i = i + 0.5:
  boundary : max over every start and end b of exp(-(t_i - b)^2 / 2), sigma = 1 s; starts/ends
             within 0.5 s of the video start or end are skipped (they say nothing)
  short    : share of second i covered by a relation shorter than 5 s
  active   : share of second i covered by an ACTION relation (not a spatial word,
             videoseek/harness/relation_kinds.py)

Example:
  python s8_frame_scorer/labels.py --manifest s8_out/splits/manifest_final.csv \\
      --pvsg_json "datasets/PVSG dataset.json" --vidor_ann data/vidor/annotation \\
      --vidvrd_ann data/vidvrd/annotations --epic_dir data/epic-kitchens-100-annotations \\
      --out s8_out/labels.jsonl
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import EDGE, SHORT_SECONDS, SIGMA, check_frozen, load_agent_module, norm_word, read_manifest, sha256_file  # noqa: E402

ROLES = ("s8_train", "tune", "test")
_KINDS = None


def is_spatial(pred) -> bool:
    global _KINDS
    if _KINDS is None:
        _KINDS = load_agent_module("relation_kinds")
    return _KINDS.is_spatial(pred)


# ------------------------------------------------------------------ readers
def read_pvsg(path):
    """{video_id: (duration, relations)}"""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    out = {}
    for rec in data.get("data", []):
        meta = rec.get("meta") or {}
        fps = float(meta.get("fps") or 5.0)
        cats = {o.get("object_id"): norm_word(o.get("category")) for o in rec.get("objects", [])}
        rels = []
        for r in rec.get("relations", []) or []:
            if not isinstance(r, (list, tuple)) or len(r) < 4:
                continue
            s, o, p, spans = r[:4]
            for a, b in spans or []:
                if a is None or b is None:
                    continue
                rels.append([cats.get(s, str(s)), norm_word(p), cats.get(o, str(o)), float(a) / fps, (float(b) + 1) / fps])
        n = meta.get("num_frames")
        out[str(rec.get("video_id"))] = (float(n) / fps if n else None, rels)
    return out


def read_vidor_like(path):
    """VidOR / VidVRD annotation JSON -> (duration, relations). end_fid is exclusive."""
    ann = json.loads(Path(path).read_text(encoding="utf-8"))
    fps = float(ann.get("fps") or 30.0)
    cats = {o["tid"]: norm_word(o["category"]) for o in ann.get("subject/objects", [])}
    rels = []
    for r in ann.get("relation_instances", []):
        b, e = int(r["begin_fid"]), int(r["end_fid"])
        if e > b:
            rels.append([cats.get(r["subject_tid"], "?"), norm_word(r["predicate"]), cats.get(r["object_tid"], "?"),
                         b / fps, e / fps])
    n = ann.get("frame_count")
    return (float(n) / fps if n else None), rels


def vidor_ann_file(root, video_id):
    for sub in ("training", "validation"):
        p = Path(root) / sub / f"{video_id}.json"
        if p.is_file():
            return p
    return None


def vidvrd_ann_file(root, video_id):
    for sub in ("train", "test"):
        p = Path(root) / sub / f"{video_id}.json"
        if p.is_file():
            return p
    return None


def _ts(x) -> float:
    h, m, s = str(x).split(":")
    return int(h) * 3600 + int(m) * 60 + float(s)


def read_epic(epic_dir):
    """{video_id: (duration or None, relations)} from the EPIC-KITCHENS-100 CSVs."""
    d = Path(epic_dir)
    out = {}
    for name in ("EPIC_100_train.csv", "EPIC_100_validation.csv"):
        p = d / name
        if not p.is_file():
            continue
        with open(p, newline="") as f:
            for r in csv.DictReader(f):
                vid = r["video_id"]
                a, b = _ts(r["start_timestamp"]), _ts(r["stop_timestamp"])
                if b > a:
                    out.setdefault(vid, [None, []])[1].append(["person", norm_word(r["verb"]), norm_word(r["noun"]), a, b])
    info = d / "EPIC_100_video_info.csv"
    if info.is_file():
        with open(info, newline="") as f:
            for r in csv.DictReader(f):
                if r["video_id"] in out:
                    out[r["video_id"]][0] = float(r["duration"])
    return {k: (v[0], v[1]) for k, v in out.items()}


def read_labels_any(path):
    """A PVSG-layout JSON (with "data", e.g. svg2test_gt.json) or JSON lines."""
    if str(path).endswith(".json"):
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        if isinstance(d, dict) and isinstance(d.get("data"), list):
            return read_pvsg(path)
    return read_jsonl(path)


def read_jsonl(path):
    out = {}
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        d = json.loads(line)
        rels = []
        for r in d.get("relations", []):
            if isinstance(r, dict):
                r = [r.get("subject"), r.get("predicate"), r.get("object"), r.get("start"), r.get("end")]
            s, p, o, a, b = r[:5]
            if a is not None and b is not None and float(b) > float(a):
                rels.append([norm_word(s), norm_word(p), norm_word(o), float(a), float(b)])
        out[str(d["video_id"])] = (float(d["duration"]) if d.get("duration") else None, rels)
    return out


# ------------------------------------------------------------------ targets
def targets(relations, duration: float, n_seconds: int | None = None):
    """Per-second soft targets (n, 3): boundary, short, active. Second i = time i + 0.5."""
    n = int(n_seconds if n_seconds is not None else max(1, math.ceil(duration)))
    t = np.arange(n, dtype=np.float32) + 0.5
    lo = np.arange(n, dtype=np.float32)
    hi = lo + 1.0
    bnd = np.zeros(n, np.float32)
    short = np.zeros(n, np.float32)
    active = np.zeros(n, np.float32)
    for s, p, o, a, b in relations:
        a, b = max(0.0, float(a)), min(float(duration), float(b))
        if b <= a:
            continue
        for x in (a, b):
            if EDGE <= x <= duration - EDGE:
                bnd = np.maximum(bnd, np.exp(-((t - x) ** 2) / (2 * SIGMA ** 2)))
        cover = np.clip(np.minimum(hi, b) - np.maximum(lo, a), 0.0, 1.0)
        if b - a < SHORT_SECONDS:
            short = np.maximum(short, cover)
        if not is_spatial(p):
            active = np.maximum(active, cover)
    return np.stack([bnd, short, active], axis=1)


def load_labels(path) -> dict:
    """{(dataset, video_id): line}"""
    out = {}
    for line in open(path, encoding="utf-8"):
        if line.strip():
            d = json.loads(line)
            out[(d["dataset"], d["video_id"])] = d
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--pvsg_json")
    ap.add_argument("--vidor_ann")
    ap.add_argument("--vidvrd_ann")
    ap.add_argument("--epic_dir")
    ap.add_argument("--svg2_labels")
    ap.add_argument("--svg2test_labels")
    ap.add_argument("--out", required=True)
    ap.add_argument("--frozen", default=None, help="frozen.json: refuse a manifest that is not the frozen one")
    a = ap.parse_args(argv)

    check_frozen(a.frozen, manifest_path=a.manifest)
    rows = [r for r in read_manifest(a.manifest) if r["role"] in ROLES]
    pvsg = read_pvsg(a.pvsg_json) if a.pvsg_json else {}
    epic = read_epic(a.epic_dir) if a.epic_dir else {}
    svg2 = read_labels_any(a.svg2_labels) if a.svg2_labels else {}
    svg2t = read_labels_any(a.svg2test_labels) if a.svg2test_labels else {}
    count, missing = Counter(), Counter()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        for r in rows:
            ds, vid = r["dataset"], r["video_id"]
            got = None
            if ds == "pvsg":
                got = pvsg.get(vid)
            elif ds == "vidor" and a.vidor_ann:
                p = vidor_ann_file(a.vidor_ann, vid)
                got = read_vidor_like(p) if p else None
            elif ds == "vidvrd" and a.vidvrd_ann:
                p = vidvrd_ann_file(a.vidvrd_ann, vid)
                got = read_vidor_like(p) if p else None
            elif ds == "epic":
                got = epic.get(vid)
            elif ds == "svg2":
                got = svg2.get(vid)
            elif ds == "svg2test":
                got = svg2t.get(vid)
            if got is None:
                missing[(ds, r["role"])] += 1
                continue
            dur, rels = got
            f.write(json.dumps({"dataset": ds, "video_id": vid, "role": r["role"], "source": r.get("source") or "",
                                "agent_tune": r.get("agent_tune", "0"), "agent_test": r.get("agent_test", "0"),
                                "clean": r.get("clean", "1") or "1", "recording": r.get("recording") or vid,
                                "duration": dur, "relations": rels}) + "\n")
            count[(ds, r["role"])] += 1
    Path(str(a.out) + ".meta.json").write_text(json.dumps({"manifest": str(a.manifest),
                                                          "manifest_sha256": sha256_file(a.manifest)}))
    print("videos with labels:", {f"{k[0]}.{k[1]}": v for k, v in sorted(count.items())})
    if missing:
        print("no labels found (skipped):", {f"{k[0]}.{k[1]}": v for k, v in sorted(missing.items())})


if __name__ == "__main__":
    main()
