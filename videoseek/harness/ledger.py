"""Reply memory, PVSG name mapping, answer guard and the "to verify" list.

Everything here is plain code: no model call, except `resolve_unmapped`, which sends the
names that code could not map to the agent's own model in ONE batched call per video.

Base fixes (on by default, each can be switched off for the remove-one-fix runs):
  B2 reply memory : every tool reply's triplets go into a ledger with merged times
  B3 name mapping : reply / final names are mapped to the closest PVSG word
  B4 answer guard : a final relation must exist in the ledger, else it is removed
  B1 support      : `to_verify` lists ledger entries whose time is unknown or short
"""
from __future__ import annotations

import difflib
import json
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
    (last word) -> close spelling (difflib >= 0.88). What is left is resolved by one batched
    model call (`resolve_unmapped`) or stays unmapped (the free name is kept).
    """

    def __init__(self, vocab, kind: str):
        self.kind = kind
        self.vocab = sorted({norm_text(v) if kind == "object" else re.sub(r"[_\-\s]+", " ", str(v)).strip().lower()
                             for v in (vocab or []) if str(v).strip()})
        self.vocab = [v for v in self.vocab if v not in NEVER_TARGET]
        self.vocab_set = set(self.vocab)
        self.by_len = sorted(self.vocab, key=len, reverse=True)
        self.cache: dict[str, str | None] = {}
        self.model_resolved: dict[str, str | None] = {}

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
        if out is None and name in self.model_resolved:
            out = self.model_resolved[name]
        self.cache[name] = out
        return out

    def unmapped(self, names) -> list[str]:
        out = []
        for n in names:
            key = norm_text(n) if self.kind == "object" else re.sub(r"[_\-\s]+", " ", str(n or "")).strip().lower()
            if key and self._code_map(key) is None and key not in self.model_resolved and key not in out:
                out.append(key)
        return out

    def set_model_answers(self, answers: dict):
        for k, v in (answers or {}).items():
            k = str(k).strip().lower()
            v = None if v in (None, "", "none", "null") else str(v).strip().lower()
            if v is not None and v not in self.vocab_set:
                v = self._code_map(v)  # only accept words of the list
            self.model_resolved[k] = v
            self.cache.pop(k, None)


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
    """The running list of everything the tool replies described (B2)."""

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

    # ---------------- B3: one batched call for names code could not map
    def unmapped_names(self):
        objs, preds = [], []
        for e in self.entries.values():
            for s, p, o in e.raw:
                objs += [s, o]
                preds.append(p)
        return self.objects.unmapped(objs), self.predicates.unmapped(preds)

    def remap_all(self):
        """Re-key entries after new model answers (names may now map to PVSG words)."""
        old = list(self.entries.values())
        self.entries = {}
        for e in old:
            for s, p, o in e.raw or {(e.subject, e.predicate, e.object)}:
                k = (self.word(s, "object"), self.word(p, "predicate"), self.word(o, "object"))
                n = self.entries.setdefault(k, Entry(*k))
                n.raw.add((s, p, o))
            n.spans += e.spans; n.rough += e.rough; n.steps += e.steps; n.tools += e.tools
            n.windows += e.windows; n.time_source |= e.time_source

    # ---------------- outputs
    def as_prompt_lines(self, limit=400) -> str:
        rows = []
        for e in sorted(self.entries.values(), key=lambda x: (min(x.steps) if x.steps else 0, x.key)):
            if e.spans:
                sp = ", ".join(f"{a:.1f}-{b:.1f}s" for a, b in merge_spans(e.spans))
            elif e.rough:
                sp = "no exact time, seen within " + ", ".join(f"{a:.1f}-{b:.1f}s" for a, b in merge_spans(e.rough))
            else:
                sp = "time unknown"
            rows.append(f"- {e.subject} | {e.predicate} | {e.object} | {sp} | seen {len(e.steps)}x ({', '.join(sorted(set(e.tools)))})")
        return "\n".join(rows[:limit])

    def to_verify(self, max_items=3, short_seconds=6.0):
        """B1: entries worth a focus call: action with unknown time, short action, action seen once.

        Entries already inside a focus window are skipped. Each item gets a focus window <= 8 s."""
        cand = []
        for e in self.entries.values():
            if e.predicate in STATIC_PREDICATES:
                continue
            spans = merge_spans(e.spans)
            where = spans or merge_spans(e.rough) or merge_spans(e.windows)
            if where and any(_overlap(sp, fw) for sp in where for fw in self.focus_windows):
                continue
            if "focus" in e.tools:
                continue
            if not spans:
                if not where:
                    continue  # no idea where: nothing to focus on
                w = where[0]
                if w[1] - w[0] >= 0.9 * max(self.duration, 1e-6):
                    continue  # only "somewhere in the video": focus cannot help
                reason, prio, centre = f"no exact time (seen within {w[0]:.1f}-{w[1]:.1f}s)", 0, (w[0] + w[1]) / 2
            elif e.total_seconds() < short_seconds:
                reason, prio, centre = "short action: check start/end", 1, (spans[0][0] + spans[0][1]) / 2
            elif len(e.steps) == 1:
                reason, prio, centre = "seen only once", 2, (spans[0][0] + spans[0][1]) / 2
            else:
                continue
            a = max(0.0, centre - 4.0)
            b = min(self.duration or centre + 4.0, a + 8.0)
            cand.append((prio, e.key, reason, [round(a, 1), round(b, 1)]))
        cand.sort(key=lambda x: (x[0], x[3][0]))
        return [{"triplet": list(k), "reason": r, "window": w} for _, k, r, w in cand[:max_items]]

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


# ---------------- B3 + B4 applied to the final graph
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


def resolve_unmapped(ledger: Ledger, config: dict, call_llm_api, get_message_content) -> dict:
    """One batched call (agent's own model) for names code could not map (B3)."""
    objs, preds = ledger.unmapped_names()
    if not objs and not preds:
        return {"called": False}
    msg = (
        "Map each free name to the single closest word of the given list, or null if none fits "
        "the same thing. Do not guess loosely related words. Never answer 'others'.\n"
        f"Object list: {json.dumps(ledger.objects.vocab)}\n"
        f"Predicate list: {json.dumps(ledger.predicates.vocab)}\n"
        f"Object names: {json.dumps(objs)}\nPredicate names: {json.dumps(preds)}\n"
        'Return JSON only: {"objects": {"name": "word or null"}, "predicates": {"name": "word or null"}}'
    )
    try:
        resp = call_llm_api(
            messages=[{"role": "user", "content": msg}],
            model_name=config["model_name"], api_base=config["api_base"], api_key=config["api_key"],
            api_version=config.get("api_version"), max_tokens=min(config.get("max_tokens", 2048), 2048),
            reasoning_effort=config.get("reasoning_effort"), seed=config.get("seed", 42),
            temperature=0.0, return_json=True, _purpose="name_mapping",
        )
        text = get_message_content(resp) or ""
        a, b = text.find("{"), text.rfind("}")
        data = json.loads(text[a:b + 1]) if a != -1 and b > a else {}
        ledger.objects.set_model_answers(data.get("objects", {}))
        ledger.predicates.set_model_answers(data.get("predicates", {}))
        ledger.remap_all()
        return {"called": True, "objects": data.get("objects", {}), "predicates": data.get("predicates", {})}
    except Exception as exc:  # mapping is best-effort
        return {"called": True, "error": str(exc)}
