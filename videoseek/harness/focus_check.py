"""S4 (--focus_check N), version 5 rules: one model call per check, chosen by code.

Old S4 picked relations "seen once" and padded the new span by half a photo gap. Version 5:
  - only ACTION relations with a span shorter than 3 s are checked (short actions are where the
    time is most often wrong: 19% right with photos 1-3 s apart, 0% beyond 5 s);
  - being seen only once is never a reason to check or drop;
  - one direct look (no planner call) at the span +- 2 s with 12 photos (about 0.5 s apart);
  - VISIBLE: yes    -> re-timed to the exact first and last photo where it is seen (no padding;
                       kept as it was if it is seen in one photo only)
    VISIBLE: no     -> that span is removed (the relation goes if no span is left)
    VISIBLE: unsure -> kept as it was
"""
from __future__ import annotations

import re

import numpy as np

from .. import prompts_v6
from .relation_kinds import is_spatial, norm_pred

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
                 margin_seconds=2.0, frames=12, short_seconds=3.0, duration=None):
        self.vr = vr
        self.config = config
        self.call = call_llm_api
        self.content = get_message_content
        self.max_checks = int(max_checks)
        self.margin = float(config.get("focus_check_margin", margin_seconds))
        self.frames = int(config.get("focus_check_frames", frames))
        self.short = float(config.get("focus_check_short", short_seconds))
        self.fps = float(vr.get_avg_fps())
        self.duration = float(duration if duration is not None else (len(vr) - 1) / self.fps)
        self.frames_sent = 0

    # ---------------- which relations: short actions, shortest first
    def pick(self, rels):
        cand = []
        for i, r in enumerate(rels):
            if is_spatial(r[2]):
                continue
            spans = [(float(a), float(b)) for a, b in (r[3] or []) if a is not None and b is not None and float(b) >= float(a)]
            short = [sp for sp in spans if sp[1] - sp[0] < self.short]
            if not short:
                continue
            span = min(short, key=lambda x: x[1] - x[0])
            cand.append((span[1] - span[0], span[0], i, span))
        cand.sort()
        return [(i, span) for _, _, i, span in cand[: self.max_checks]]

    # ---------------- one look
    def look(self, subj, pred, obj, span):
        w0 = max(0.0, span[0] - self.margin)
        w1 = min(self.duration, span[1] + self.margin)
        n = max(2, self.frames)
        idx = np.unique(np.linspace(int(w0 * self.fps), min(len(self.vr) - 1, int(w1 * self.fps)), num=n, dtype=int))
        frames = [self.vr[int(k)].asnumpy() for k in idx]
        times = [round(float(k) / self.fps, 2) for k in idx]
        self.frames_sent += len(frames)
        prompt = (
            f"Frames from {w0:.1f}s to {w1:.1f}s. Frame timestamps (seconds): {', '.join(f'{t:.2f}' for t in times)}\n"
            f"Check ONE relation: \"{subj} {pred} {obj}\" (reported at about {span[0]:.1f}s to {span[1]:.1f}s).\n"
            "Is this exact relation visible in these frames? Judge only what you can see.\n"
            "Answer in exactly three lines:\n"
            "VISIBLE: yes / no / unsure\n"
            "FIRST: <timestamp of the first frame where it is visible, or none>\n"
            "LAST: <timestamp of the last frame where it is visible, or none>"
        )
        if prompts_v6.enabled(self.config):
            prompt = prompt.replace("Answer in exactly three lines:", prompts_v6.VERIFY + "\nAnswer in exactly three lines:")
        from ..tools.scenegraph_tools import _format_visual_content
        content = _format_visual_content(frames, [f"{t:.2f}s" for t in times], prompt, self.config)
        resp = self.call(
            messages=[{"role": "user", "content": content}],
            model_name=self.config["model_name"], api_base=self.config["api_base"], api_key=self.config["api_key"],
            api_version=self.config.get("api_version"), max_tokens=min(int(self.config.get("max_tokens", 4096)), 512),
            reasoning_effort=self.config.get("reasoning_effort"), seed=self.config.get("seed", 42),
            temperature=self.config.get("temperature", 0.2), _purpose="focus_check",
        )
        text = self.content(resp) or ""
        verdict, first, last = _parse(text)
        return {"window": [round(w0, 2), round(w1, 2)], "frame_times": times, "reply": text[:600],
                "verdict": verdict, "first": first, "last": last}

    # ---------------- apply
    def check(self, rels, cats):
        log = []
        rels = [list(r) for r in rels]
        drop = set()
        for i, span in self.pick(rels):
            r = rels[i]
            subj, obj, pred = cats.get(r[0], str(r[0])), cats.get(r[1], str(r[1])), norm_pred(r[2])
            entry = {"relation": [subj, pred, obj], "span": [round(span[0], 2), round(span[1], 2)]}
            try:
                res = self.look(subj, pred, obj, span)
            except Exception as exc:  # a failed check never changes the graph
                entry.update({"error": f"{type(exc).__name__}: {exc}", "action": "kept"})
                log.append(entry)
                continue
            entry.update(res)
            spans = [[float(a), float(b)] for a, b in r[3]]
            k = next((j for j, sp in enumerate(spans) if abs(sp[0] - span[0]) < 1e-6 and abs(sp[1] - span[1]) < 1e-6), None)
            first, last = res["first"], res["last"]
            if res["verdict"] == "no" and k is not None:
                spans.pop(k)
                entry["action"] = "dropped span" if spans else "dropped relation"
                if not spans:
                    drop.add(i)
            elif (res["verdict"] == "yes" and k is not None and first is not None and last is not None
                  and first < last and res["window"][0] - 0.3 <= first and last <= res["window"][1] + 0.3):
                spans[k] = [max(0.0, first), min(self.duration, last)]
                entry["action"] = "re-timed"
                entry["new_span"] = [round(spans[k][0], 2), round(spans[k][1], 2)]
            else:
                entry["action"] = "kept"
            r[3] = spans
            log.append(entry)
        return [r for j, r in enumerate(rels) if j not in drop], log
