"""Version 7 notebook: what every frame showed, and the three rules that turn it into time spans.

The agent reports, for EVERY frame it is shown, the entities it can see and every state and action
it can see in that frame (docs/HARNESS_RUNBOOK.md, part "Version 7"). The notebook keeps, for each
relation (subject id, predicate, object id), one mark per frame:

    yes      listed in that frame
    no       not listed, and both entities visible in that frame (so it is not happening)
    unclear  listed as unclear, or one of the two entities not visible (cannot be judged)

From these marks, code (never the model) builds the spans:

    Rule 1 (actions): a piece is a run of "yes" frames with no "no" between them (and, for actions,
        no gap over ACTION_JOIN_GAP s between two "yes" frames). It starts half-way between the last
        "no" before it and its first "yes", and ends half-way between its last "yes" and the next
        "no". Without a "no" on a side, half-way to the nearest frame of any kind; at the video
        edge, the edge. No limit on how far half-way reaches (the agreed rule; --v7_action_cap N would
        limit each side of an action to N s, off by default).
    Rule 2 (states): the same, but "yes" frames are joined across any gap (a state holds until a
        frame shows it is not there), and the half-way steps are not capped.
    Rule 3: a single sighting is never thrown away: a one-frame piece gets a span by Rule 1.

The notebook also says what is still OPEN, so the agent can decide what to check next:
    seen once        an action piece with one "yes" frame
    start/end rough  the nearest "no" (or frame) is more than ROUGH_GAP s away from a piece edge
    accepted         the agent closed the item without looking again (the span is kept as built)
"""
from __future__ import annotations

import re

from ..harness.relation_kinds import is_spatial, norm_pred

ACTION_JOIN_GAP = 3.0   # s: two "yes" frames of an action further apart than this are separate pieces
MAX_HALF_GAP = None     # s or None: default limit for one side of an action (None = plain half-way)
ROUGH_GAP = 2.0         # s: an edge is "rough" when the nearest frame beyond it is further than this
SNAP = 0.5              # s: a reported frame time is matched to a sent frame within this distance

_ID = re.compile(r"^E\d+$", re.I)


def _eid(x):
    s = str(x or "").strip().upper()
    return s if _ID.match(s) else None


class Notebook:
    def __init__(self, duration: float, action_cap=MAX_HALF_GAP):
        self.duration = float(duration)
        self.action_cap = float(action_cap) if action_cap else None   # None: plain half-way (the agreed rule)
        self.entities = {}          # "E1" -> {"category": str, "looks": str, "look": n}
        self.frames = {}            # t -> {"visible": set, "look": n}
        self.marks = {}             # (s, p, o) -> {t: "yes" | "no" | "unclear"}
        self.order = []             # relation keys in order of first report -> R1, R2, ...
        self.accepted = {}          # "R3" -> reason
        self.dropped = []           # reported items the code could not use (logged)

    # ---------------------------------------------------------------- filling
    def add_entities(self, items, look: int):
        for e in items or []:
            if not isinstance(e, dict):
                continue
            eid = _eid(e.get("id"))
            cat = str(e.get("category") or "").strip().lower()
            if not eid or not cat:
                self.dropped.append({"look": look, "entity": e, "why": "needs an id like E3 and a category"})
                continue
            if eid not in self.entities:
                self.entities[eid] = {"category": cat, "looks": str(e.get("looks") or "").strip(), "look": look}

    def _triplet(self, t, look):
        if not isinstance(t, (list, tuple)) or len(t) < 3:
            return None
        s, p, o = _eid(t[0]), norm_pred(t[1]), _eid(t[2])
        if not s or not o or not p:
            self.dropped.append({"look": look, "triplet": t, "why": "needs [E_subject, predicate, E_object]"})
            return None
        if s not in self.entities or o not in self.entities:
            self.dropped.append({"look": look, "triplet": t, "why": "unknown entity id"})
            return None
        return (s, p, o)

    def add_look(self, reported_frames, sent_times, look: int):
        """reported_frames: the reply's "frames" list; sent_times: the frame times this look showed.
        Returns how many reported frames were matched to a sent frame."""
        sent = sorted(float(x) for x in sent_times)
        matched = 0
        seen_now = set()
        for fr in reported_frames or []:
            if not isinstance(fr, dict):
                continue
            try:
                t_rep = float(fr.get("t"))
            except (TypeError, ValueError):
                self.dropped.append({"look": look, "frame": str(fr)[:200], "why": "no time t"})
                continue
            t = min(sent, key=lambda x: abs(x - t_rep)) if sent else None
            if t is None or abs(t - t_rep) > SNAP:
                self.dropped.append({"look": look, "frame_t": t_rep, "why": "not one of the frames shown"})
                continue
            if t in seen_now:
                continue
            seen_now.add(t)
            matched += 1
            vis = {v for v in (_eid(x) for x in (fr.get("visible") or [])) if v}
            self.frames[t] = {"visible": vis, "look": look}
            for key in ("states", "actions"):
                for trip in fr.get(key) or []:
                    k = self._triplet(trip, look)
                    if k:
                        vis.update((k[0], k[2]))       # listing a relation means both are visible
                        self._mark(k, t, "yes")
            for trip in fr.get("unclear") or []:
                k = self._triplet(trip, look)
                if k and self.marks.get(k, {}).get(t) != "yes":
                    self._mark(k, t, "unclear")
        # frames shown but not reported: nothing can be said about them
        for t in sent:
            if t not in self.frames:
                self.frames[t] = {"visible": set(), "look": look, "not_reported": True}
        self._fill_absences()
        return matched

    def _mark(self, k, t, v):
        if k not in self.marks:
            self.marks[k] = {}
            self.order.append(k)
        self.marks[k][t] = v

    def _fill_absences(self):
        """Every frame that does not list a known relation: "no" when both entities are visible
        there, else "unclear". Re-run after every look, so a relation first reported in look 3
        also gets marks in the frames of looks 1 and 2."""
        for k, m in self.marks.items():
            for t, info in self.frames.items():
                if t in m:
                    continue
                m[t] = "no" if (k[0] in info["visible"] and k[2] in info["visible"]) else "unclear"

    def accept(self, items, look: int):
        ids = {self.rid(k): k for k in self.order}
        for a in items or []:
            if not isinstance(a, dict):
                continue
            rid = str(a.get("id") or "").strip().upper()
            if rid in ids:
                self.accepted[rid] = str(a.get("why") or "").strip()[:300] or "accepted"
            else:
                self.dropped.append({"look": look, "accept": a, "why": "unknown notebook id"})

    # ---------------------------------------------------------------- reading
    def rid(self, k) -> str:
        return f"R{self.order.index(k) + 1}"

    def kind(self, k) -> str:
        return "state" if is_spatial(k[1]) else "action"

    def _all_times(self):
        return sorted(self.frames)

    def pieces(self, k):
        """The pieces of one relation with their spans (the three rules) and statuses."""
        kind = self.kind(k)
        m = self.marks.get(k, {})
        obs = sorted((t, v) for t, v in m.items() if v in ("yes", "no"))
        allt = self._all_times()
        out, cur = [], []
        for t, v in obs:
            if v == "yes":
                if cur and kind == "action" and t - cur[-1] > ACTION_JOIN_GAP:
                    out.append(cur)
                    cur = []
                cur.append(t)
            elif cur:
                out.append(cur)
                cur = []
        if cur:
            out.append(cur)
        res = []
        for ys in out:
            first, last = ys[0], ys[-1]
            prev_no = max((t for t, v in obs if v == "no" and t < first), default=None)
            next_no = min((t for t, v in obs if v == "no" and t > last), default=None)
            prev_any = max((t for t in allt if t < first), default=None)
            next_any = min((t for t in allt if t > last), default=None)
            start, start_rough = self._edge(first, prev_no, prev_any, kind, -1)
            end, end_rough = self._edge(last, next_no, next_any, kind, +1)
            if len(ys) == 1 and kind == "action":
                status = "seen once"
            elif start_rough or end_rough:
                status = "start/end rough"
            else:
                status = "confirmed"
            res.append({"frames_yes": [round(x, 2) for x in ys], "first": round(first, 2), "last": round(last, 2),
                        "start": round(start, 2), "end": round(end, 2), "status": status,
                        "no_before": prev_no, "no_after": next_no})
        return res

    def _edge(self, t, no_t, any_t, kind, sign):
        """Rule 1 / 2 / 3 for one edge. Returns (time, rough)."""
        edge = 0.0 if sign < 0 else self.duration
        ref = no_t if no_t is not None else any_t
        if ref is None:                       # nothing observed beyond this frame: the video edge
            gap = abs(t - edge)
            if kind == "state" or self.action_cap is None or gap <= self.action_cap:
                return edge, gap > ROUGH_GAP and kind == "action"
            return t + sign * self.action_cap, True
        half = abs(t - ref) / 2.0
        rough = abs(t - ref) > ROUGH_GAP
        if kind == "action" and self.action_cap is not None:
            half = min(half, self.action_cap)
        return t + sign * half, rough

    def open_items(self):
        items = []
        for k in self.order:
            rid = self.rid(k)
            if rid in self.accepted:
                continue
            for p in self.pieces(k):
                if p["status"] != "confirmed" and (self.kind(k) == "action" or p["status"] == "start/end rough"):
                    items.append((rid, k, p))
        return items

    def render(self, max_rows: int = 40) -> str:
        """The compact notebook text shown to the agent."""
        lines = ["ENTITIES: " + "; ".join(f"{e} = {v['category']} ({v['looks']})" if v["looks"] else f"{e} = {v['category']}"
                                          for e, v in sorted(self.entities.items(), key=lambda x: int(x[0][1:])))]
        rows = []
        for k in self.order:
            rid = self.rid(k)
            ps = self.pieces(k)
            if not ps:
                continue
            desc = ", ".join(
                (f"{p['first']:g}" if p["first"] == p["last"] else f"{p['first']:g}-{p['last']:g}") + f" [{p['status']}]"
                for p in ps)
            acc = f"  ACCEPTED: {self.accepted[rid]}" if rid in self.accepted else ""
            rows.append(f"{rid} {k[0]} {k[1]} {k[2]} ({self.kind(k)}): seen in frames {desc}{acc}")
        if len(rows) > max_rows:
            rows = rows[:max_rows] + [f"... {len(rows) - max_rows} more relations not shown"]
        lines += rows or ["(nothing reported yet)"]
        op = self.open_items()
        lines.append("OPEN: " + ("; ".join(f"{rid} {p['first']:g}-{p['last']:g} s ({p['status']})" for rid, _, p in op[:25])
                                 if op else "nothing"))
        return "\n".join(lines)

    def snapshot(self) -> dict:
        """The notebook as JSON, for the logs and the steps report."""
        return {
            "entities": {e: dict(v) for e, v in self.entities.items()},
            "relations": [{"id": self.rid(k), "subject": k[0], "predicate": k[1], "object": k[2], "kind": self.kind(k),
                           "pieces": self.pieces(k), "accepted": self.accepted.get(self.rid(k))} for k in self.order],
            "open": [{"id": rid, "first": p["first"], "last": p["last"], "status": p["status"]}
                     for rid, _, p in self.open_items()],
            "frames_seen": len(self.frames),
        }

    def to_graph(self) -> dict:
        """The final graph (seconds) in the format the answer step writes: objects + relations_seconds."""
        ids = sorted(self.entities, key=lambda e: int(e[1:]))
        num = {e: i + 1 for i, e in enumerate(ids)}
        objects = [{"object_id": num[e], "category": self.entities[e]["category"]} for e in ids]
        rels = []
        for k in self.order:
            spans = [[p["start"], p["end"]] for p in self.pieces(k) if p["end"] > p["start"]]
            if spans:
                rels.append([num[k[0]], num[k[2]], k[1], spans])
        return {"objects": objects, "relations_seconds": rels}
