"""Code rules applied to the final graph, after the answer step. No model calls here
(S4 focus checks make their own calls, see focus_check.py).

Order (each step is logged in harness_log.json -> "post"):
  1. S2 spatial evidence (--spatial_evidence N): drop a spatial/state relation that the tool
     replies reported fewer than N times. dev80 ref, offline: N=3 -> precision 14.6 -> 20.1,
     lenient recall 31.0 -> 26.1 (spatial relations are 61% of base's output, 9% right).
  2. S4 focus checks (--focus_check N): at most N one-call looks at doubtful action relations;
     confirm, re-time or drop, never add.
  3. S1 static prior (--static_prior): a spatial/state relation spans the whole video.
  4. Base time rule (--time_pad, default 2 s with --base_v2): widen every span by the pad on
     both sides, clip to the video, merge overlaps. The agent only sees sampled frames (about one
     every 4 s in skim), so its spans start and end on a frame and are too short.
     Offline: dev80 ref 31.0 -> 35.8 lenient, 20.6 -> 24.4 strict; the other 258 train videos
     35.1 -> 40.8 lenient, 21.8 -> 25.2 strict, precision up as well.
"""
from __future__ import annotations

import re

from .ledger import STATIC_PREDICATES, merge_spans


def norm_pred(p) -> str:
    return re.sub(r"[_\-\s]+", " ", str(p or "")).strip().lower()


def is_static(p) -> bool:
    return norm_pred(p) in STATIC_PREDICATES


def _cats(graph):
    return {o.get("object_id"): str(o.get("category", "")) for o in graph.get("objects") or [] if isinstance(o, dict)}


def ledger_entry(ledger, cats, rel):
    """The ledger entry (tool reports) that matches a final relation, or None."""
    if ledger is None:
        return None
    s, o, p = rel[0], rel[1], rel[2]
    key = (ledger.word(cats.get(s, s), "object"), ledger.word(p, "predicate"), ledger.word(cats.get(o, o), "object"))
    return ledger.entries.get(key)


def mentions(ledger, cats, rel) -> int:
    e = ledger_entry(ledger, cats, rel)
    return len(e.steps) if e else 0


def _merge(spans):
    out = []
    for a, b in sorted((float(a), float(b)) for a, b in spans if b > a):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def postprocess_graph(graph: dict, ledger=None, duration: float = 0.0, time_pad: float = 0.0,
                      static_prior: bool = False, spatial_min: int = 0, checker=None):
    """graph: the open-vocabulary graph from the answer step
    ({"objects": [{"object_id", "category"}], "relations_seconds": [[sid, oid, pred, [[s, e], ...]]]}).
    Returns (graph, report)."""
    report = {"relations_in": 0, "spatial_dropped": [], "focus_checks": [], "static_whole_video": 0,
              "time_pad_s": time_pad, "relations_out": 0}
    rels = [r for r in graph.get("relations_seconds") or [] if isinstance(r, (list, tuple)) and len(r) >= 4]
    report["relations_in"] = len(rels)
    cats = _cats(graph)
    dur = float(duration or 0.0)

    # 1. S2 spatial evidence
    if spatial_min and spatial_min > 0 and ledger is not None and ledger.entries:
        kept = []
        for r in rels:
            m = mentions(ledger, cats, r)
            if is_static(r[2]) and m < spatial_min:
                report["spatial_dropped"].append([cats.get(r[0], r[0]), norm_pred(r[2]), cats.get(r[1], r[1]), m])
            else:
                kept.append(r)
        rels = kept

    # 2. S4 focus checks (the checker decides which relations and makes the calls)
    if checker is not None and rels:
        rels, report["focus_checks"] = checker.check(rels, cats, ledger)

    # 3. S1 static prior + 4. time rule
    out = []
    for r in rels:
        s, o, p, spans = r[0], r[1], r[2], r[3]
        spans = [[float(a), float(b)] for a, b in (spans or []) if b is not None and a is not None and float(b) >= float(a)]
        if static_prior and is_static(p) and dur > 0:
            spans = [[0.0, dur]]
            report["static_whole_video"] += 1
        elif time_pad and time_pad > 0:
            spans = [[max(0.0, a - time_pad), min(dur, b + time_pad) if dur > 0 else b + time_pad] for a, b in spans]
        spans = _merge(spans)
        if spans:
            out.append([s, o, p, spans] + list(r[4:]))
    graph["relations_seconds"] = out
    report["relations_out"] = len(out)
    return graph, report


__all__ = ["postprocess_graph", "is_static", "norm_pred", "mentions", "ledger_entry", "merge_spans"]
