"""S4 (--focus_check N): focus as a checker, chosen by code, one model call per check.

Why (dev80 Exp 1): the old fix made the planner use focus (2.8 uses per video, 3 calls each:
planner + vlm + extraction). Relations reported ONLY by focus were right 5% of the time;
relations that focus CONFIRMED after another tool had seen them were right about 28%.
Relations reported once were right 6.8%, relations shorter than 2 s 6.1%.

So here focus never adds anything. After the answer step, code picks at most N final ACTION
relations that are doubtful (reported by at most one tool reply, or shorter than 2 s), and for
each sends ONE direct look (no planner call) at an 8 s window with about 8 frames:
  VISIBLE: no      -> that span is removed (the relation goes if no span is left)
  VISIBLE: yes     -> kept; a span of <= 6 s is re-timed to the first/last frame where it is seen
  VISIBLE: unsure  -> kept as it was
"""
from __future__ import annotations

import re

import numpy as np

from .post import is_static, mentions, norm_pred

_TS = r"(\d+(?:\.\d+)?)"


def _parse(text: str):
    t = (text or "").lower()
    v = re.search(r"visible\s*[:=]\s*\**\s*(yes|no|unsure)", t)
    first = re.search(rf"first\s*[:=]\s*\**\s*{_TS}", t)
    last = re.search(rf"last\s*[:=]\s*\**\s*{_TS}", t)
    return (v.group(1) if v else "unsure",
            float(first.group(1)) if first else None,
            float(last.group(1)) if last else None)


class FocusChecker:
    def __init__(self, vr, config: dict, call_llm_api, get_message_content, max_checks=2,
                 window_seconds=8.0, frames=8, short_seconds=2.0, retime_max_seconds=6.0, duration=None):
        self.vr = vr
        self.config = config
        self.call = call_llm_api
        self.content = get_message_content
        self.max_checks = int(max_checks)
        self.window = float(config.get("focus_check_seconds", window_seconds))
        factor = max(1, int(config.get("frame_sampling_factor", 1) or 1))
        self.frames = min(16, int(config.get("focus_check_frames", frames)) * factor)
        self.short = float(short_seconds)
        self.retime_max = float(retime_max_seconds)
        self.fps = float(vr.get_avg_fps())
        self.duration = float(duration if duration is not None else (len(vr) - 1) / self.fps)
        self.frames_sent = 0

    # ---------------- which relations
    def pick(self, rels, cats, ledger):
        cand = []
        for i, r in enumerate(rels):
            if is_static(r[2]):
                continue
            spans = [(float(a), float(b)) for a, b in (r[3] or []) if b is not None and float(b) >= float(a)]
            if not spans:
                continue
            m = mentions(ledger, cats, r) if ledger is not None else None
            total = sum(b - a for a, b in spans)
            if m is not None and m <= 1:
                prio, why = 0, f"reported by {m} tool repl{'y' if m == 1 else 'ies'}"
            elif total < self.short:
                prio, why = 1, f"shorter than {self.short:.0f} s"
            else:
                continue
            span = min(spans, key=lambda x: x[1] - x[0])
            cand.append((prio, total, i, span, why, m))
        cand.sort(key=lambda x: (x[0], x[1], x[3][0]))
        return cand[: self.max_checks]

    # ---------------- one look
    def look(self, subj, pred, obj, span):
        c = (span[0] + span[1]) / 2.0
        w0 = max(0.0, c - self.window / 2.0)
        w1 = min(self.duration, w0 + self.window)
        w0 = max(0.0, w1 - self.window)
        n = max(2, self.frames)
        idx = np.unique(np.linspace(int(w0 * self.fps), min(len(self.vr) - 1, int(w1 * self.fps)), num=n, dtype=int))
        frames = [self.vr[int(k)].asnumpy() for k in idx]
        times = [round(float(k) / self.fps, 1) for k in idx]
        self.frames_sent += len(frames)
        prompt = (
            f"Frames from {w0:.1f}s to {w1:.1f}s. Frame timestamps (seconds): {', '.join(f'{t:.1f}' for t in times)}\n"
            f"Check ONE relation: \"{subj} {pred} {obj}\" (reported at about {span[0]:.1f}s to {span[1]:.1f}s).\n"
            "Is this exact relation visible in these frames? Judge only what you can see.\n"
            "Answer in exactly three lines:\n"
            "VISIBLE: yes / no / unsure\n"
            "FIRST: <timestamp of the first frame where it is visible, or none>\n"
            "LAST: <timestamp of the last frame where it is visible, or none>"
        )
        from ..tools.scenegraph_tools import _format_visual_content
        content = _format_visual_content(frames, [f"{t:.1f}s" for t in times], prompt, self.config)
        resp = self.call(
            messages=[{"role": "user", "content": content}],
            model_name=self.config["model_name"], api_base=self.config["api_base"], api_key=self.config["api_key"],
            api_version=self.config.get("api_version"), max_tokens=min(int(self.config.get("max_tokens", 4096)), 512),
            reasoning_effort=self.config.get("reasoning_effort"), seed=self.config.get("seed", 42),
            temperature=self.config.get("temperature", 0.2), _purpose="focus_check",
        )
        text = self.content(resp) or ""
        verdict, first, last = _parse(text)
        gap = (w1 - w0) / max(1, len(times) - 1)
        return {"window": [round(w0, 2), round(w1, 2)], "frame_times": times, "reply": text[:600],
                "verdict": verdict, "first": first, "last": last, "frame_gap": round(gap, 2)}

    # ---------------- apply
    def check(self, rels, cats, ledger):
        log = []
        rels = [list(r) for r in rels]
        drop = set()
        for prio, total, i, span, why, m in self.pick(rels, cats, ledger):
            r = rels[i]
            subj, obj, pred = cats.get(r[0], str(r[0])), cats.get(r[1], str(r[1])), norm_pred(r[2])
            entry = {"relation": [subj, pred, obj], "span": [round(span[0], 2), round(span[1], 2)],
                     "why": why, "mentions": m}
            try:
                res = self.look(subj, pred, obj, span)
            except Exception as exc:  # a failed check never changes the graph
                entry.update({"error": f"{type(exc).__name__}: {exc}", "action": "kept"})
                log.append(entry)
                continue
            entry.update(res)
            spans = [[float(a), float(b)] for a, b in r[3]]
            k = next((j for j, sp in enumerate(spans) if abs(sp[0] - span[0]) < 1e-6 and abs(sp[1] - span[1]) < 1e-6), None)
            if res["verdict"] == "no" and k is not None:
                spans.pop(k)
                entry["action"] = "dropped span" if spans else "dropped relation"
                if not spans:
                    drop.add(i)
            elif (res["verdict"] == "yes" and k is not None and res["first"] is not None and res["last"] is not None
                  and res["first"] <= res["last"] and (span[1] - span[0]) <= self.retime_max
                  and res["window"][0] - 0.5 <= res["first"] and res["last"] <= res["window"][1] + 0.5):
                half = res["frame_gap"] / 2.0
                spans[k] = [max(0.0, res["first"] - half), min(self.duration, res["last"] + half)]
                entry["action"] = "re-timed"
                entry["new_span"] = [round(spans[k][0], 2), round(spans[k][1], 2)]
            else:
                entry["action"] = "kept"
            r[3] = spans
            log.append(entry)
        return [r for j, r in enumerate(rels) if j not in drop], log
