"""Version 5: code rules on the final graph, after the answer step.

Spans are NEVER widened or moved by a fixed rule (no 2 s pad, no frame-gap rule): the times are
the agent's own. Each step is logged in harness_log.json -> "post", and the graph before this
step is kept in answer_log.json -> "graph_before_harness_post" (so tools/harness/replay_post.py
can redo or undo it offline).

1. Never-seen-together check (on with --base_v5, off with --no_seen_check). No model call.
   A final relation is removed when its subject word and its object word never appear together
   in ANY ONE tool reply (overview, skim or focus text). A relation seen only once is kept: one
   look may be the only time it was visible. Offline on dev80 (lenient labels, tIoU 0.5, F1 per
   video), this exact code on saved runs:
     Aditi ref    : removes 78 of 1772 relations (1.0 per video), only 4 of them right;
                    F1 20.6 -> 20.8, 24 videos better / 4 worse
     ref2 (rerun) : removes 100 of 1835, 5 right; F1 19.6 -> 19.9, 25 better / 3 worse
     version 2    : removes 22 of 2119, 1 right; F1 20.3 -> 20.3, 13 better / 1 worse
     version 3    : (without its 2 s pad) removes 52 of 1264, 1 right; F1 21.4 -> 21.9, 21 better / 1 worse
   On the version 5 measures (compare_runs.py, lenient, one-to-one) it is about NEUTRAL on ref:
   action P/R/F1 26.6/24.0/25.3 -> 27.1/23.5/25.2, spatial recall 34.2 -> 33.9 (4 human relations
   lost, none gained). It stays in the base as agreed; the replays ref_seen / v5_noseen measure it
   again on the real version 5 run, and --no_seen_check turns it off if spatial recall drops.
2. S4 (--focus_check N, optional): at most N one-call looks at SHORT action relations
   (a span < 3 s); re-time to the photos that show it, drop only on a clear "no"
   (videoseek/harness/focus_check.py).
"""
from __future__ import annotations

import re

from .relation_kinds import is_spatial, norm_pred

_STOP = {"on", "in", "of", "to", "at", "with", "from", "the", "a", "an", "front", "next", "over",
         "beside", "by"}


def _toks(s) -> list:
    return re.findall(r"[a-z]+", str(s or "").lower())


def _stem(w: str) -> str:
    """Rough stem so plural and verb forms match: knives/knife, tables/table, glasses/glass,
    holding/holds/hold."""
    if len(w) > 4 and w.endswith("ves"):
        return w[:-3] + "f"
    for suf in ("ing", "es", "s", "ed"):
        if suf == "s" and w.endswith("ss"):
            continue
        if len(w) > 4 and w.endswith(suf):
            w = w[: -len(suf)]
            break
    if len(w) > 3 and w.endswith("e"):
        w = w[:-1]
    return w


def text_stems(text) -> set:
    return {_stem(t) for t in _toks(text)}


def word_in(word, stems: set) -> bool:
    """All content words of `word` (e.g. 'table cloth') appear in the reply (plural/verb forms ok)."""
    ws = [_stem(t) for t in _toks(word) if t not in _STOP] or [_stem(t) for t in _toks(word)]
    return all(w in stems for w in ws)


def seen_together(subj, obj, reply_stems) -> bool:
    return any(word_in(subj, st) and word_in(obj, st) for st in reply_stems)


def _cats(graph):
    return {o.get("object_id"): str(o.get("category", "")) for o in graph.get("objects") or [] if isinstance(o, dict)}


def _merge(spans):
    out = []
    for a, b in sorted((float(a), float(b)) for a, b in spans if b >= a):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def postprocess_graph(graph: dict, reply_texts=None, duration: float = 0.0, seen_check: bool = True,
                      checker=None):
    """graph: the open-vocabulary graph from the answer step
    ({"objects": [{"object_id", "category"}], "relations_seconds": [[sid, oid, pred, [[s, e], ...]]]}).
    reply_texts: the overview/skim/focus reply texts, in order. Returns (graph, report)."""
    report = {"relations_in": 0, "seen_check": bool(seen_check), "never_seen_together": [],
              "focus_checks": [], "relations_out": 0}
    rels = [r for r in graph.get("relations_seconds") or [] if isinstance(r, (list, tuple)) and len(r) >= 4]
    report["relations_in"] = len(rels)
    cats = _cats(graph)

    # 1. never-seen-together check (skipped when there is no reply text at all)
    texts = [t for t in (reply_texts or []) if isinstance(t, str) and t.strip()]
    if seen_check and texts:
        stems = [text_stems(t) for t in texts]
        kept = []
        for r in rels:
            s, o = cats.get(r[0], str(r[0])), cats.get(r[1], str(r[1]))
            if seen_together(s, o, stems):
                kept.append(r)
            else:
                report["never_seen_together"].append([s, norm_pred(r[2]), o])
        rels = kept

    # 2. S4 focus checks (the checker picks the relations and makes the calls)
    if checker is not None and rels:
        rels, report["focus_checks"] = checker.check(rels, cats)

    out = []
    for r in rels:
        spans = [[float(a), float(b)] for a, b in (r[3] or []) if a is not None and b is not None and float(b) >= float(a)]
        spans = _merge(spans)
        if spans:
            out.append([r[0], r[1], r[2], spans] + list(r[4:]))
    graph["relations_seconds"] = out
    report["relations_out"] = len(out)
    return graph, report


__all__ = ["postprocess_graph", "seen_together", "text_stems", "word_in", "is_spatial", "norm_pred"]
