"""Ledger of what the tool replies reported, used by the harness v2 switches.

Plain code, no model call. The ledger collects every reply triplet (from the in-reply
RELATIONS: list with --base_v2, or from Aditi's logging-only extraction call), with merged times
and the number of mentions. It is used to:
  S2 spatial evidence : count how often a spatial relation was reported (post.py)
  S3 answer guard     : remove final relations that no tool reply reported (map_and_guard_graph)
  S4 focus checks     : find doubtful action relations (reported once) (focus_check.py)
Names are only MATCHED here (spelling, plural, verb form, people words: VocabMapper). The output
is never renamed: the old name mapping (B3) and its batched model call were removed, since
98-99% of final words were already PVSG words on dev80 and renaming changed 0.01 objects per video.
The old reply memory (B2) and "to verify" list (B1) were removed as well (see docs/HARNESS_V2_PLAN.md).
"""
from __future__ import annotations

import difflib
import re
from dataclasses import dataclass, field

# Predicates that describe a state (spatial, support, posture): they usually last long
# (83% of PVSG train spatial relations are "long"), so an overview mention without a
# time is given the overview's frame range. Actions without a time stay unknown.
STATIC_PREDICATES = {
    "on", "in", "inside", "beside", "next to", "near", "in front of", "behind", "above",
    "below", "under", "over", "on top of", "attached to", "hanging from", "sitting on",
    "standing on", "lying on", "leaning on", "wearing",
}

_STOP = {"the", "a", "an", "of", "some", "small", "large", "big", "little"}

# Common words for people that no spelling rule maps to the PVSG words. Applied only when the
# target word exists in the vocabulary. "others" is never a mapping target (Test 2: 175
# predictions used it, 2 were correct).
PEOPLE = {
    "person": "adult", "man": "adult", "woman": "adult", "people": "adult", "lady": "adult",
    "guy": "adult", "adult": "adult", "girl": "child", "boy": "child", "kid": "child",
    "toddler": "baby", "infant": "baby",
}
NEVER_TARGET = {"others"}


def norm_text(s) -> str:
    """'Adult 1 (red shirt)' -> 'adult'; 'in_front_of' -> 'in front of'."""
    s = str(s or "").lower()
    s = re.sub(r"\(.*?\)|\[.*?\]", " ", s)
    s = re.sub(r"[_\-]+", " ", s)
    s = re.sub(r"\b(?:id|object|instance|#)?\s*\d+\b", " ", s)
    s = re.sub(r"[^a-z\s/]", " ", s)
    words = [w for w in s.split() if w not in _STOP]
    return " ".join(words).strip()


def _singular(w: str) -> str:
    if w.endswith("ies") and len(w) > 4:
        return w[:-3] + "y"
    if w.endswith(("ches", "shes", "xes", "sses")):
        return w[:-2]
    if w.endswith("s") and not w.endswith("ss") and len(w) > 3:
        return w[:-1]
    return w


_BARE_PREPOSITIONS = {"on", "in", "over", "toward", "beside", "next to", "in front of", "behind",
                      "under", "above", "near", "inside"}
_PARTICLES = {"up", "down", "off", "out", "away", "onto", "into"}


def _verb_stem(w: str) -> str:
    if w.endswith("ing") and len(w) > 5:
        w = w[:-3]
        if len(w) > 2 and w[-1] == w[-2]:
            w = w[:-1]  # sitting -> sit
        return w
    if w.endswith("es") and w[:-2].endswith(("sh", "ch", "x", "ss")):
        return w[:-2]
    if w.endswith("s") and not w.endswith("ss") and len(w) > 3:
        return w[:-1]
    return w


def _verb_key(phrase: str):
    words = phrase.split()
    if not words:
        return None
    rest = tuple(x for x in words[1:] if x not in _PARTICLES)
    return (_verb_stem(words[0]), rest)


class VocabMapper:
    """Maps free names to a closed word list (PVSG objects or predicates).

    Order: exact -> singular -> whole vocab word inside the name (longest first) -> head noun
    (last word) -> close spelling (difflib >= 0.88). What is left stays unmapped (the free name).
    """

    def __init__(self, vocab, kind: str):
        self.kind = kind
        self.vocab = sorted({norm_text(v) if kind == "object" else re.sub(r"[_\-\s]+", " ", str(v)).strip().lower()
                             for v in (vocab or []) if str(v).strip()})
        self.vocab = [v for v in self.vocab if v not in NEVER_TARGET]
        self.vocab_set = set(self.vocab)
        self.by_len = sorted(self.vocab, key=len, reverse=True)
        self.cache: dict[str, str | None] = {}

    def enabled(self) -> bool:
        return bool(self.vocab)

    def _code_map(self, name: str):
        if not name:
            return None
        if name in self.vocab_set:
            return name
        sing = " ".join(_singular(w) for w in name.split())
        if sing in self.vocab_set:
            return sing
        for v in self.by_len:  # whole vocab word/phrase inside the name
            if self.kind == "predicate" and v in _BARE_PREPOSITIONS:
                continue  # "dancing on" must not become "on"
            if re.search(rf"(?:^|\s){re.escape(v)}(?:\s|$)", sing):
                return v
        if self.kind == "object":
            head = _singular(name.split()[-1])
            if head in self.vocab_set:
                return head
            for w in reversed(sing.split()):
                if PEOPLE.get(w) in self.vocab_set:
                    return PEOPLE[w]
        if self.kind == "predicate":  # holds -> holding, sits on -> sitting on, picks up -> picking
            key = _verb_key(name)
            for v in self.vocab:
                if _verb_key(v) == key:
                    return v
        close = difflib.get_close_matches(sing, self.vocab, n=1, cutoff=0.88)
        return close[0] if close else None

    def map(self, raw) -> str | None:
        name = norm_text(raw) if self.kind == "object" else re.sub(r"[_\-\s]+", " ", str(raw or "")).strip().lower()
        if name in self.cache:
            return self.cache[name]
        out = self._code_map(name)
        self.cache[name] = out
        return out

@dataclass
class Entry:
    subject: str            # word used (PVSG word if mapped, else normalized free name)
    predicate: str
    object: str
    raw: set = field(default_factory=set)      # raw (s, p, o) strings seen
    spans: list = field(default_factory=list)  # [[start, end], ...] times the replies stated
    rough: list = field(default_factory=list)  # window / overview-frame ranges (no stated time)
    steps: list = field(default_factory=list)
    tools: list = field(default_factory=list)
    windows: list = field(default_factory=list)  # tool windows the mentions came from
    time_source: set = field(default_factory=set)

    @property
    def key(self):
        return (self.subject, self.predicate, self.object)

    def total_seconds(self) -> float:
        return sum(max(0.0, e - s) for s, e in merge_spans(self.spans))

    def best_spans(self):
        """Stated times if any, else the rough ranges."""
        return merge_spans(self.spans) if self.spans else merge_spans(self.rough)


def merge_spans(spans, gap=1.5):
    out = []
    for s, e in sorted((float(a), float(b)) for a, b in spans if a is not None and b is not None and b >= a):
        if out and s <= out[-1][1] + gap:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out


class Ledger:
    """The running list of everything the tool replies described."""

    def __init__(self, obj_vocab=None, pred_vocab=None, duration: float = 0.0, map_names: bool = True):
        self.duration = float(duration or 0.0)
        self.map_names = map_names
        self.objects = VocabMapper(obj_vocab, "object")
        self.predicates = VocabMapper(pred_vocab, "predicate")
        self.entries: dict[tuple, Entry] = {}
        self.focus_windows: list = []

    # ---------------- names
    def word(self, raw, kind):
        mapper = self.objects if kind == "object" else self.predicates
        if self.map_names and mapper.enabled():
            m = mapper.map(raw)
            if m:
                return m
        return norm_text(raw) if kind == "object" else re.sub(r"[_\-\s]+", " ", str(raw or "")).strip().lower()

    # ---------------- adding replies
    def add_reply(self, triplets, tool: str, step: int, window=None, frame_times=None):
        """triplets: [[subject, predicate, object, start|None, end|None], ...] (extract_reply_triplets)."""
        if tool == "focus" and window:
            self.focus_windows.append([float(window[0]), float(window[1])])
        for t in triplets or []:
            if not isinstance(t, (list, tuple)) or len(t) < 3:
                continue
            s, p, o = (self.word(t[0], "object"), self.word(t[1], "predicate"), self.word(t[2], "object"))
            if not s or not p or not o:
                continue
            start = t[3] if len(t) > 3 else None
            end = t[4] if len(t) > 4 else None
            if tool == "overview" and start is not None and end is not None and float(start) == 0.0 and float(end) == 0.0:
                start = end = None  # overview replies write [0, 0] for "no time" (Test 1 / F3 check)
            e = self.entries.setdefault((s, p, o), Entry(s, p, o))
            e.raw.add((str(t[0]), str(t[1]), str(t[2])))
            e.steps.append(step)
            e.tools.append(tool)
            if window:
                e.windows.append([float(window[0]), float(window[1])])
            if start is not None or end is not None:
                a = float(start if start is not None else end)
                b = float(end if end is not None else start)
                e.spans.append([min(a, b), max(a, b)])
                e.time_source.add("reply")
            elif tool in ("skim", "focus") and window:
                e.rough.append([float(window[0]), float(window[1])])
                e.time_source.add("window")
            elif tool == "overview" and p in STATIC_PREDICATES and frame_times:
                e.rough.append([float(min(frame_times)), float(max(frame_times))])
                e.time_source.add("overview_frames")
            else:
                e.time_source.add("none")

    # ---------------- outputs
    def to_json(self):
        return [
            {"subject": e.subject, "predicate": e.predicate, "object": e.object,
             "spans": merge_spans(e.spans), "rough_spans": merge_spans(e.rough),
             "mentions": len(e.steps), "steps": e.steps,
             "tools": e.tools, "time_source": sorted(e.time_source),
             "raw": sorted(list(r) for r in e.raw)}
            for e in self.entries.values()
        ]


def _overlap(a, b):
    return min(a[1], b[1]) - max(a[0], b[0]) > 0


# ---------------- S3 answer guard applied to the final graph (map_names is always False in v2)
def map_and_guard_graph(graph: dict, ledger: Ledger, map_names=True, guard=True):
    """Rename final objects/predicates to PVSG words (B3) and remove relations no reply
    described (B4). Returns (graph, report). Safety: the guard is skipped when the ledger is
    empty or when it would remove every relation (logged)."""
    report = {"renamed_objects": [], "renamed_predicates": [], "guard_removed": [], "guard_skipped": None}
    objs = graph.get("objects") or []
    id2cat = {}
    for o in objs:
        if not isinstance(o, dict):
            continue
        cat = str(o.get("category", o.get("label", ""))).strip()
        if map_names:
            new = ledger.word(cat, "object")
            if new and new != cat.lower():
                report["renamed_objects"].append([cat, new])
                o["category"] = new
                cat = new
        id2cat[o.get("object_id", o.get("id"))] = cat.lower()
    rels = graph.get("relations_seconds") or []
    keys = set(ledger.entries)
    kept, removed = [], []
    for r in rels:
        if not (isinstance(r, (list, tuple)) and len(r) >= 4):
            kept.append(r)
            continue
        s, o, p, spans = r[0], r[1], r[2], r[3]
        if map_names:
            newp = ledger.word(p, "predicate")
            if newp and newp != str(p).lower():
                report["renamed_predicates"].append([p, newp])
                p = newp
        sc = id2cat.get(s, ledger.word(s, "object") if isinstance(s, str) else None)
        oc = id2cat.get(o, ledger.word(o, "object") if isinstance(o, str) else None)
        key = (ledger.word(sc, "object") if sc else None, ledger.word(p, "predicate"), ledger.word(oc, "object") if oc else None)
        row = [s, o, p, spans] + list(r[4:])
        if guard and keys and key not in keys:
            removed.append({"relation": [sc, p, oc], "reason": "no tool reply described this triplet"})
        else:
            kept.append(row)
    if guard and keys and rels and not kept:
        report["guard_skipped"] = "guard would remove every relation; kept all"
        kept = [[r[0], r[1], r[2], r[3]] + list(r[4:]) if isinstance(r, (list, tuple)) else r for r in rels]
        removed = []
    elif guard and not keys:
        report["guard_skipped"] = "ledger empty (reply triplet extraction failed?)"
    report["guard_removed"] = removed
    graph["relations_seconds"] = kept
    return graph, report
