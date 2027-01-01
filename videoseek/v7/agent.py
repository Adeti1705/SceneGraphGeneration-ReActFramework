"""Version 7: the informed agent ("look and decide"). Switched on with --v7; everything else unchanged.

Pipeline (docs/HARNESS_RUNBOOK.md, part "Version 7"; notes: Version7_walkthrough.pdf):
  1. code: change signal -> CHANGE MAP (score file if --frame_scores_dir has one for the video,
     else the built-in 1 fps change scan used by S7 scout). No model call.
  2. code: BACKBONE frames (evenly, both ends, about one every 8 s), empty NOTEBOOK, BUDGET.
  3. look 1 (overview): ONE call sees the backbone frames + change map + budget; it reports every
     frame (visible entities, states, actions, unclear), registers entities with IDs, and chooses
     its next move.
  4. code: files the frames in the notebook; takes the frames off the budget.
  5. look 2, 3, ...: ONE call per look checks up to 6 windows the agent chose (range, frames,
     question each), with the change map, notebook and budget; it reports every frame and chooses
     its next move. Repeat until it answers or the budget is spent.
  6. code: builds the graph from the notebook (videoseek/v7/notebook.py: rules 1-3).
There is no separate planner call and no answer call: every model call is a look.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from decord import VideoReader

from ..core import Action, Observation, Trajectory, TrajectoryStep
from ..harness.frames import load_score_scan, scan_video, score_peaks
from ..tools.scenegraph_tools import _format_visual_content, _ontology_guidance, _to_open_vocabulary_graph
from ..utils import (
    call_llm_api,
    convert_to_free_form_text_representation,
    drain_recorded_calls,
    get_message_content,
    load_subtitles,
    start_call_recording,
    stop_call_recording,
)
from . import prompts
from .notebook import ACTION_JOIN_GAP, ROUGH_GAP, Notebook

MAX_WINDOWS = 6
MIN_WIN_FRAMES, MAX_WIN_FRAMES = 3, 10
QUIET_MIN = 8.0          # s: a stretch below the median change for this long is "quiet"


def auto_frame_budget(duration: float) -> int:
    """Frames per video when --v7_frame_budget is auto: 16 + 0.4 per second, between 32 and 72."""
    return int(min(72, max(32, round(16 + 0.4 * float(duration)))))


def parse_reply(text: str):
    """The first {...} block of the reply as JSON, or None."""
    if not isinstance(text, str):
        return None
    i, j = text.find("{"), text.rfind("}")
    if i < 0 or j <= i:
        return None
    try:
        d = json.loads(text[i:j + 1])
        return d if isinstance(d, dict) else None
    except json.JSONDecodeError:
        return None


class InformedAgentV7:
    def __init__(self, config: dict, video_path: str, subtitle_path: str = None,
                 output_dir: str = "./output/scenegraph", verbose: bool = False, **_):
        self.config = config
        self.video_path = video_path
        self.vr = VideoReader(video_path)
        self.frame_count = len(self.vr)
        if self.frame_count == 0:
            raise ValueError(f"Video contains no frames: {video_path}")
        self.source_fps = float(self.vr.get_avg_fps())
        if not math.isfinite(self.source_fps) or self.source_fps <= 0:
            raise ValueError(f"Video has invalid source FPS {self.source_fps!r}: {video_path}")
        self.video_id = Path(video_path).stem
        self.verbose = verbose
        exact = self.frame_count / self.source_fps
        self.duration = round(exact, 2)
        self.t_last = (self.frame_count - 1) / self.source_fps
        annotation_fps = float(config.get("scenegraph_fps", 5))
        h, w = self.vr[0].asnumpy().shape[:2]
        self.video_meta = {"height": h, "width": w, "fps": annotation_fps, "duration": self.duration,
                           "num_frames": round(exact * annotation_fps)}
        self.subtitles = load_subtitles(subtitle_path)

        self.looks_max = max(1, int(config.get("v7_looks") or 4))
        fb = str(config.get("v7_frame_budget") or "auto").strip().lower()
        self.frames_max = auto_frame_budget(self.duration) if fb == "auto" else max(8, int(fb))
        self.max_per_look = max(MIN_WIN_FRAMES, int(config.get("v7_max_frames_per_look") or 32))
        n_bb = int(min(16, max(6, round(self.duration / 8.0) + 1)))
        self.n_backbone = int(min(n_bb, self.max_per_look, max(6, self.frames_max // 2)))

        self.action_cap = float(config["v7_action_cap"]) if config.get("v7_action_cap") else None
        self.notebook = Notebook(self.duration, action_cap=self.action_cap)
        self.ledger = None                      # (version 5 ledger; not used here)
        self.answer_log: dict = {}
        self.log_errors: list = []
        self.forced_answer_last_step = False
        self.trajectory_steps: list = []
        self.frames_used = 0
        self.looks_used = 0
        self.harness_log: dict = {
            "settings": {
                "agent": "v7 (informed agent, look and decide)",
                "looks_max": self.looks_max, "frames_max": self.frames_max,
                "frame_budget_rule": "auto: 16 + 0.4 x seconds, 32..72" if fb == "auto" else f"fixed {self.frames_max}",
                "max_frames_per_look": self.max_per_look, "max_windows_per_look": MAX_WINDOWS,
                "backbone_frames": self.n_backbone,
                "rules": {"action_join_gap_s": ACTION_JOIN_GAP,
                          "action_max_half_gap_s": self.action_cap if self.action_cap else "none (plain half-way)",
                          "rough_gap_s": ROUGH_GAP},
                "model": config.get("model_name"),
            },
            "focus_uses": 0, "focus_clipped": 0, "frames_sent": 0, "post": None,
            "v7": {"looks": []},
        }

    # ------------------------------------------------------------------ step 1: change map
    def _change_signal(self):
        sd = self.config.get("frame_scores_dir")
        if sd and (Path(sd) / f"{self.video_id}.json").is_file():
            scan = load_score_scan(sd, self.video_id, self.duration, self.config)
            if scan.get("method") == "scores":
                return scan, f"score file ({(scan.get('summary') or {}).get('source') or Path(sd).name})"
        scan = scan_video(self.vr, self.config)
        return scan, f"built-in change scan, 1 per s ({scan.get('features')})"

    def _change_map(self):
        scan, source = self._change_signal()
        times = np.asarray(scan.get("times") or [], dtype=float)
        score = np.asarray(scan.get("score") or [], dtype=float)
        info = {"source": source, "strong": [], "weak": [], "quiet": [], "cuts": [round(float(c), 1) for c in scan.get("cuts") or []]}
        if len(times) >= 3 and len(times) == len(score):
            peaks = score_peaks(times, score, 0.0, self.duration)
            val = {p: float(score[int(np.argmin(np.abs(times - p)))]) for p in peaks}
            strong_thr = float(score.mean() + score.std())
            info["strong"] = sorted(round(p, 1) for p in peaks if val[p] >= strong_thr)[:40]
            info["weak"] = sorted(round(p, 1) for p in peaks if val[p] < strong_thr)[:20]
            med = float(np.median(score))
            run = None
            for t, s in zip(times, score):
                if s <= med:
                    run = [t, t] if run is None else [run[0], t]
                else:
                    if run and run[1] - run[0] >= QUIET_MIN:
                        info["quiet"].append([round(run[0], 1), round(run[1], 1)])
                    run = None
            if run and run[1] - run[0] >= QUIET_MIN:
                info["quiet"].append([round(run[0], 1), round(run[1], 1)])
        fmt = lambda xs: " ".join(f"{x:g}" for x in xs) or "none"  # noqa: E731
        text = "\n".join([
            f"source: {source}",
            f"strong peaks (s): {fmt(info['strong'])}",
            f"weak peaks (s): {fmt(info['weak'])}",
            "quiet stretches: " + (", ".join(f"{a:g}-{b:g} s" for a, b in info["quiet"]) or "none"),
            f"scene cuts (s): {fmt(info['cuts'])}",
            f"video length: {self.duration:g} s",
        ])
        return text, info

    # ------------------------------------------------------------------ helpers
    def _budget_text(self, frames_now: int) -> str:
        looks_after = self.looks_max - self.looks_used - 1
        frames_after = self.frames_max - self.frames_used - frames_now
        return (f"This look uses {frames_now} frames. After it: {max(0, looks_after)} look(s) and "
                f"{max(0, frames_after)} frame(s) left (of {self.looks_max} looks / {self.frames_max} frames for this video). "
                f"At most {self.max_per_look} frames and {MAX_WINDOWS} windows per look; {MIN_WIN_FRAMES}-{MAX_WIN_FRAMES} frames per window.")

    def _frames_at(self, times):
        idx = sorted({int(min(self.frame_count - 1, max(0, round(t * self.source_fps)))) for t in times})
        frames = self.vr.get_batch(idx).asnumpy()
        return [f for f in frames], [i / self.source_fps for i in idx]

    def _call(self, prompt_text, frames, labels, purpose):
        content = _format_visual_content(frames, labels, prompt_text, self.config)
        kw = dict(model_name=self.config["model_name"], api_base=self.config["api_base"], api_key=self.config["api_key"],
                  api_version=self.config.get("api_version"),
                  max_tokens=max(int(self.config.get("max_tokens") or 4096), 8192),
                  reasoning_effort=self.config.get("reasoning_effort"), seed=self.config.get("seed", 42),
                  temperature=self.config.get("temperature", 0.2))
        resp = call_llm_api(messages=[{"role": "system", "content": prompts.SYSTEM}, {"role": "user", "content": content}],
                            _purpose=purpose, **kw)
        raw = get_message_content(resp) or ""
        reply = parse_reply(raw)
        repaired = False
        if reply is None and raw.strip():
            r2 = call_llm_api(messages=[{"role": "user", "content": prompts.REPAIR.format(raw=raw[:12000])}],
                              _purpose="v7_repair", **kw)
            raw2 = get_message_content(r2) or ""
            reply = parse_reply(raw2)
            repaired = reply is not None
            if repaired:
                raw = raw + "\n\n[repaired reply]\n" + raw2
        return raw, reply, repaired

    def _plan_windows(self, nxt: dict):
        """The agent's windows, clipped to the video and fitted to the budget (logged)."""
        notes, wins = [], []
        for i, w in enumerate((nxt.get("windows") or [])[:MAX_WINDOWS]):
            if not isinstance(w, dict):
                continue
            try:
                s, e = float(w.get("start")), float(w.get("end"))
            except (TypeError, ValueError):
                notes.append(f"window {i + 1} has no usable start/end")
                continue
            s, e = max(0.0, min(s, self.t_last)), max(0.0, min(e, self.t_last))
            if e < s:
                s, e = e, s
            if e - s < 0.5:
                e = min(self.t_last, s + 1.0)
                s = max(0.0, e - 1.0)
            try:
                n = int(w.get("frames") or 6)
            except (TypeError, ValueError):
                n = 6
            n = min(MAX_WIN_FRAMES, max(MIN_WIN_FRAMES, n))
            wins.append({"label": chr(65 + len(wins)), "start": round(s, 2), "end": round(e, 2), "frames": n,
                         "question": str(w.get("question") or "").strip()[:300],
                         "requested": {k: w.get(k) for k in ("start", "end", "frames")}})
        allowed = min(self.frames_max - self.frames_used, self.max_per_look)
        total = sum(w["frames"] for w in wins)
        if wins and total > allowed:
            f = allowed / total
            for w in wins:
                w["frames"] = max(MIN_WIN_FRAMES, int(math.floor(w["frames"] * f)))
            while len(wins) > 1 and sum(w["frames"] for w in wins) > allowed:
                notes.append(f"window {wins[-1]['label']} dropped: budget")
                wins.pop()
            if sum(w["frames"] for w in wins) > allowed:
                if allowed >= MIN_WIN_FRAMES:
                    wins[0]["frames"] = allowed
                else:
                    notes.append("not enough frames left for a window")
                    wins = []
            notes.append(f"frames fitted to the budget: {total} asked, {sum(w['frames'] for w in wins)} given")
        return wins, notes

    # ------------------------------------------------------------------ one look
    def _look(self, kind: str, times_by_window, windows, thought: str, change_text: str):
        items, all_frames, labels, sent = [], [], [], []
        for wlabel, times in times_by_window:
            frames, real = self._frames_at(times)
            for f, t in zip(frames, real):
                if any(abs(t - x) < 1e-6 for x in sent):
                    continue
                sent.append(t)
                all_frames.append(f)
                labels.append(f"{t:.1f}s" + (f" (window {wlabel})" if wlabel else ""))
                items.append((len(sent), t, wlabel))
        n = len(sent)
        if kind == "overview":
            task = prompts.OVERVIEW_TASK
        else:
            task = prompts.LOOK_TASK.format(n=self.looks_used + 1, windows="\n".join(
                f"window {w['label']}: {w['start']:g}-{w['end']:g} s, {w['frames']} frames, question: {w['question'] or '(none)'}"
                for w in windows))
        subs = convert_to_free_form_text_representation(self.subtitles, content_type="subtitle") if self.subtitles else ""
        text = prompts.user_prompt(task, _ontology_guidance(self.config), subs, change_text,
                                   self.notebook.render(), self._budget_text(n), prompts.frame_labels(items))
        raw, reply, repaired = self._call(text, all_frames, labels, "v7_" + kind)
        self.looks_used += 1
        self.frames_used += n
        self.harness_log["frames_sent"] = self.frames_used
        reply = reply or {}
        self.notebook.add_entities(reply.get("new_entities"), self.looks_used)
        matched = self.notebook.add_look(reply.get("frames"), sent, self.looks_used)
        self.notebook.accept(reply.get("accept"), self.looks_used)
        nxt = reply.get("next") if isinstance(reply.get("next"), dict) else {}
        snap = self.notebook.snapshot()
        entry = {
            "look": self.looks_used, "kind": kind, "why_chosen": thought, "windows": windows,
            "frame_times": [round(t, 2) for t in sent], "num_frames": n, "frames_reported": matched,
            "parse_ok": bool(reply), "repaired": repaired, "new_entities": reply.get("new_entities") or [],
            "accept": reply.get("accept") or [], "next": nxt,
            "budget_after": {"looks_left": self.looks_max - self.looks_used, "frames_left": self.frames_max - self.frames_used},
            "notebook_after": snap,
        }
        self.harness_log["v7"]["looks"].append(entry)
        if not reply:
            self.log_errors.append({"video": self.video_id, "step": self.looks_used,
                                    "message": "v7: reply was not valid JSON (after one repair try)"})
        action = Action(function_name=kind, parameters={"windows": windows} if windows else {},
                        function_id=f"{kind}:{self.looks_used}")
        step_extra = {
            "frame_times": entry["frame_times"], "num_frames": n, "used_window": None,
            "vlm_prompt_full": text, "vlm_reply_full": raw, "windows": windows,
            "notebook_after": snap, "budget_after": entry["budget_after"], "next": nxt,
            "model_calls": drain_recorded_calls(),
        }
        self.trajectory_steps.append(TrajectoryStep(step_id=self.looks_used, thought=thought, action=action,
                                                    observation=Observation(action, raw), extra=step_extra))
        if self.verbose:
            print(f"[V7 look {self.looks_used}] {kind}: {n} frames, {matched} reported; next = {nxt.get('action')}")
        return nxt

    # ------------------------------------------------------------------ run
    def run(self, query_instruction: str = "Generate a complete spatio-temporal scene graph for this video.") -> Trajectory:
        start_call_recording()
        finish = "agent answered"
        try:
            change_text, change_info = self._change_map()
            self.harness_log["v7"]["change_map"] = change_info
            bb = list(np.linspace(0.0, self.t_last, self.n_backbone))
            self.harness_log["v7"]["backbone"] = [round(float(t), 2) for t in bb]
            nxt = self._look("overview", [(None, bb)], [], "Start: look at evenly spread frames over the whole video.",
                             change_text)
            while True:
                act = str(nxt.get("action") or "").strip().lower()
                if act != "look":
                    finish = "agent answered" if act == "answer" else "no valid next move (treated as answer)"
                    break
                if self.looks_used >= self.looks_max:
                    finish = "budget: no looks left"
                    break
                if self.frames_max - self.frames_used < MIN_WIN_FRAMES:
                    finish = "budget: no frames left"
                    break
                windows, notes = self._plan_windows(nxt)
                if not windows:
                    finish = "no usable windows (treated as answer)"
                    break
                plan = [(w["label"], list(np.linspace(w["start"], w["end"], w["frames"]))) for w in windows]
                for w in windows:
                    w["notes"] = notes
                nxt = self._look("look", plan, windows, str(nxt.get("why") or ""), change_text)
        except Exception as exc:  # keep what the notebook has; the video is logged, not lost
            finish = f"error: {type(exc).__name__}: {exc}"
            self.log_errors.append({"video": self.video_id, "step": self.looks_used, "message": finish})
        finally:
            stop_call_recording()

        graph = self.notebook.to_graph()
        cleaned = _to_open_vocabulary_graph(json.loads(json.dumps(graph)), self.video_id, self.video_meta)
        final = {"objects": cleaned["objects"], "relations_seconds": cleaned["relations_seconds"]}
        final_answer = json.dumps(final, ensure_ascii=False)
        self.harness_log["v7"]["finish_reason"] = finish
        self.harness_log["v7"]["notebook_final"] = self.notebook.snapshot()
        self.harness_log["v7"]["dropped"] = self.notebook.dropped[:300]
        self.answer_log = {
            "prompt_full": None, "prompt_tokens": None, "raw_reply": final_answer,
            "parse_ok_first_try": True, "retry_used": False, "retry_raw_reply": None, "parse_ok_after_retry": None,
            "placeholder_objects_removed": [], "graph_before_cleanup": graph, "graph_after_cleanup": cleaned,
            "graph_before_harness_post": cleaned, "error": None if not finish.startswith("error") else finish,
            "harness": {"v7_finish": finish},
        }
        ans = Action(function_name="answer", parameters={}, function_id="answer:code")
        self.trajectory_steps.append(TrajectoryStep(
            step_id=self.looks_used + 1, thought=f"Finish: {finish}. The code builds the graph from the notebook.",
            action=ans, observation=Observation(ans, final_answer),
            extra={"num_frames": 0, "frame_times": [], "model_calls": [], "notebook_after": self.notebook.snapshot()}))
        return Trajectory(question=query_instruction, steps=self.trajectory_steps, final_answer=final_answer,
                          finish_reason="answer_tool")
