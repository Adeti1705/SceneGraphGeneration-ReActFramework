"""Smoke test for harness v2 (new base + switches). No API calls: the model is faked.

Run:  python -m tests.test_harness_smoke
Makes a 40 s synthetic video and runs the agent with (a) Aditi's settings (ref), (b) --base_v2,
(c) base + S1/S2/S3, (d) base + S4 focus checks, (e) base + S5 + S10 + scout frames, and checks
the logs, the model calls and the final graph.
"""
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import videoseek.scenegraph_agent as agent_mod  # noqa: E402
import videoseek.tools.scenegraph_tools as tools_mod  # noqa: E402
from videoseek.harness.reply_list import split_relation_list  # noqa: E402

OBJS = {"thing": ["adult", "cup", "table", "knife", "others", "spoon"], "stuff": ["floor", "wall"]}
PREDS = ["holding", "on", "picking", "cutting", "standing on", "next to", "dancing on"]


def make_video(path, seconds=40, fps=10):
    import cv2
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (64, 48))
    for i in range(seconds * fps):
        t = i / fps
        img = np.full((48, 64, 3), 40, np.uint8)
        if 12 <= t < 14 or 30 <= t < 31:       # two short busy moments
            img[:, :] = (np.random.rand(48, 64, 3) * 255).astype(np.uint8)
        elif t >= 20:                          # a scene change at 20 s
            img[:, :] = (200, 120, 30)
        w.write(img)
    w.release()


def resp(text):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text))], usage=None)


class FakeModel:
    def __init__(self, plan, with_list=True):
        self.plan = list(plan)
        self.calls = []
        self.prompts = {}
        self.with_list = with_list

    def __call__(self, messages=None, _purpose=None, **kw):
        self.calls.append(_purpose)
        last = messages[-1]["content"]
        text = last if isinstance(last, str) else " ".join(c.get("text", "") for c in last if isinstance(c, dict))
        self.prompts.setdefault(_purpose, []).append(text)
        wants_list = self.with_list and "RELATIONS:" in text
        if _purpose == "planner":
            return resp(self.plan.pop(0) if self.plan else "ACTION: tool_call('answer')")
        if _purpose == "vlm":
            if "Short Clip Interval" in text:
                r = "Woman picks up the knife between 12.5s and 13.5s."
                return resp(r + ("\nRELATIONS:\nwoman | picks up | knife | 12.5-13.5" if wants_list else ""))
            if "Segment Interval" in text:
                r = ("A woman (red shirt) is holding a coffee cup from 0s to 10s. The cup is on the table. "
                     "Around 12s to 14s the woman picks up a knife.")
                lst = "\nRELATIONS:\n- Woman 1 | holds | coffee cup | 0-10\n- cup | on | table | 0.0 - 20.0\n- woman | picks up | knife | 12-14"
                return resp(r + (lst if wants_list else ""))
            r = ("Objects: adult (red shirt), cup, table, knife. The adult is holding a cup; the cup is on the "
                 "table. The table stands on the floor near the wall; nothing else moves in these frames.")
            lst = "\n\n**RELATIONS:**\nadult | holding | cup | ?\ncup | on | table | ?"
            return resp(r + (lst if wants_list else ""))
        if _purpose == "triplet_extract":
            if "picks up the knife between" in text:
                return resp(json.dumps({"triplets": [["woman", "picks up", "knife", 12.5, 13.5]]}))
            return resp(json.dumps({"triplets": [["Woman 1", "holds", "coffee cup", 0, 10],
                                                 ["cup", "on", "table", None, None],
                                                 ["woman", "picks up", "knife", None, None]]}))
        if _purpose == "focus_check":
            if "dancing on" in text:
                return resp("VISIBLE: no\nFIRST: none\nLAST: none")
            return resp("VISIBLE: yes\nFIRST: 12.0\nLAST: 13.0")
        if _purpose == "answer":
            return resp(json.dumps({
                "objects": [{"object_id": 1, "category": "woman"}, {"object_id": 2, "category": "coffee cup"},
                            {"object_id": 3, "category": "table"}, {"object_id": 4, "category": "knife"},
                            {"object_id": 5, "category": "others"}],
                "relations_seconds": [[1, 2, "holds", [[0, 10]]], [2, 3, "on", [[0, 20]]],
                                      [1, 4, "picks up", [[12.5, 13.5]]],
                                      [1, 3, "dancing on", [[5, 6]]],        # made up: no tool reported it
                                      [5, 3, "on", [[0, 5]]]]}))
        return resp("{}")


def run(video, cfg_extra, plan, with_list=True):
    fake = FakeModel(plan, with_list=with_list)
    agent_mod.call_llm_api = fake
    tools_mod.call_llm_api = fake
    cfg = {"model_name": "fake", "api_base": "x", "api_key": "k", "max_steps": 10, "pure_react": True,
           "vocab_mode": "reference", "scenegraph_object_categories": OBJS, "scenegraph_predicates": PREDS,
           "log_reply_triplets": True, "frame_sampling_factor": 1}
    cfg.update(cfg_extra)
    a = agent_mod.SceneGraphAgent(cfg, str(video), output_dir=tempfile.mkdtemp())
    traj = a.run()
    return a, traj, fake


def rels_of(traj):
    g = json.loads(traj.final_answer)
    cats = {o["object_id"]: o["category"] for o in g["objects"]}
    return {(cats[s], p, cats[o]): spans for s, o, p, spans in g["relations_seconds"]}


def test_parser():
    prose, t, found = split_relation_list("Text here.\n\nRELATIONS:\n- a | on | b | 1-2\n* c | holding | d | ?\nnot a row\n")
    assert found and prose == "Text here.\n\n\nnot a row" and t == [["a", "on", "b", 1.0, 2.0], ["c", "holding", "d", None, None]], (prose, t)
    _, t, found = split_relation_list("x\n### RELATIONS\n| subject | predicate | object | start-end |\n| `a` | on | b | 3.5s to 7s |")
    assert found and t == [["a", "on", "b", 3.5, 7.0]], t
    _, t, found = split_relation_list("no list in this reply")
    assert not found and t == []
    txt = "**Relations:**\n- adult holding cup\n- cup on table\nMore prose."
    assert split_relation_list(txt) == (txt, [], False), "title-case heading must not be cut"
    prose, t, found = split_relation_list("Prose.\nRELATIONS:\na | on | b | 1-2\nLater I also saw a dog.")
    assert found and t == [["a", "on", "b", 1.0, 2.0]] and "Later I also saw a dog." in prose, (prose, t)
    txt = "Prose.\nRELATIONS:\nThe adult holds the cup.\na | on | b | 1-2"
    assert split_relation_list(txt) == (txt, [], False), "prose right after the header: leave untouched"
    _, t, found = split_relation_list("Prose.\nRELATIONS:\n```\na | on | b | 1-2\n```")
    assert found and t == [["a", "on", "b", 1.0, 2.0]], t
    print("parser ok")


def main():
    test_parser()
    tmp = Path(tempfile.mkdtemp())
    video = tmp / "v.mp4"
    make_video(video)
    plan = ["ACTION: tool_call('overview')",
            "ACTION: tool_call('skim', start_time=0, end_time=20, query='q')",
            "ACTION: tool_call('focus', start_time=9, end_time=17, query='verify picks up knife')",
            "ACTION: tool_call('answer')"]

    # (a) ref: Aditi's settings, unchanged (extraction call after each tool reply, no post rules)
    a, traj, fake = run(video, {}, plan)
    assert traj.final_answer, "ref run did not answer"
    assert fake.calls.count("triplet_extract") == 3, fake.calls
    assert a.harness_log["post"] is None and a.harness_log["settings"]["base_v2"] is False
    assert all("RELATIONS:" not in p for p in fake.prompts["vlm"]), "ref prompts changed"
    r = rels_of(traj)
    assert r[("woman", "picks up", "knife")] == [[12.5, 13.5]], r
    ref_calls = len(fake.calls)
    print("ref ok; calls:", ref_calls, fake.calls)

    # (b) new base: relation list in the reply, no extraction call, time rule, honest focus
    a, traj, fake = run(video, {"base_v2": True}, plan)
    hl = a.harness_log
    assert "triplet_extract" not in fake.calls, fake.calls
    assert len(fake.calls) == ref_calls - 3, (len(fake.calls), ref_calls)
    assert hl["relation_list"]["found"] == 3 and hl["relation_list"]["triplets"] == 6, hl["relation_list"]
    tool_msgs = [m["content"] for m in a.messages if m.get("role") == "tool"]
    assert not any("RELATIONS" in m for m in tool_msgs), "relation list leaked into the history"
    assert "| holds |" not in a.answer_log["prompt_full"]
    focus_msg = [m for m in tool_msgs if "'focus'" in m][0]
    assert "Focus looked only at 9.0s to 13.0s (you asked for 9.0s to 17.0s" in focus_msg, focus_msg[:300]
    assert hl["focus_clipped"] == 1
    assert any("cut to its first 4s" in p for p in fake.prompts["planner"])
    r = rels_of(traj)
    assert r[("woman", "picks up", "knife")] == [[10.5, 15.5]], r          # 12.5-13.5 widened by 2 s
    assert r[("woman", "holds", "coffee cup")] == [[0.0, 12.0]], r
    steps = [s for s in traj.steps if s.action.function_name == "skim"]
    assert steps[0].extra["reply_triplets_source"] == "reply_list"
    assert any(e["subject"] == "adult" and e["predicate"] == "picking" and len(e["steps"]) == 2 for e in a.ledger.to_json())
    print("base ok; calls:", len(fake.calls), "post:", {k: hl["post"][k] for k in ("relations_in", "relations_out")})

    # (b2) a reply without the list: one fallback extraction call per such reply
    a, traj, fake = run(video, {"base_v2": True}, plan, with_list=False)
    assert a.harness_log["relation_list"]["missing"] == 3, a.harness_log["relation_list"]
    n_fb = a.harness_log["relation_list"]["fallback_extract_calls"]
    assert fake.calls.count("triplet_extract") == n_fb == 3, (fake.calls, n_fb)
    print("fallback ok;", n_fb, "fallback calls")

    # (c) base + S1 static prior + S2 spatial evidence + S3 answer guard
    a, traj, fake = run(video, {"base_v2": True, "static_prior": True, "spatial_evidence": 3, "answer_guard": True}, plan)
    hl = a.harness_log
    r = rels_of(traj)
    assert ("woman", "dancing on", "table") not in r, "guard failed"
    assert any("dancing on" in str(x) for x in hl["answer_guard"]["guard_removed"])
    assert ("coffee cup", "on", "table") not in r, "S2 should drop 'on' seen 2x"
    assert hl["post"]["spatial_dropped"], hl["post"]
    a, traj, fake = run(video, {"base_v2": True, "static_prior": True, "spatial_evidence": 2}, plan)
    r = rels_of(traj)
    assert r[("coffee cup", "on", "table")] == [[0.0, a.duration]], r     # S1: whole video
    print("S1/S2/S3 ok")

    # (d) base + S4 focus checks: at most 2 one-call checks, never adds
    a, traj, fake = run(video, {"base_v2": True, "focus_check": 2}, plan)
    hl = a.harness_log
    assert fake.calls.count("focus_check") == 2, fake.calls
    assert "planner" not in fake.calls[fake.calls.index("answer"):], "checks must not call the planner"
    acts = {tuple(c["relation"]): c["action"] for c in hl["post"]["focus_checks"]}
    assert acts[("woman", "dancing on", "table")] == "dropped relation", acts
    assert acts[("woman", "picks up", "knife")] == "re-timed", acts
    r = rels_of(traj)
    assert ("woman", "dancing on", "table") not in r
    s0, s1 = r[("woman", "picks up", "knife")][0]
    assert 9.0 < s0 < 10.0 and 15.0 < s1 < 16.0, (s0, s1)                 # 12-13 +- half gap, then +- 2 s
    assert len(r) <= 5 and hl["frames_sent_focus_checks"] == 16
    print("S4 ok;", acts)

    # (e) base + S5 output rules + S10 definitions + scout frames
    a, traj, fake = run(video, {"base_v2": True, "output_rules": True, "predicate_definitions": True,
                                "frame_select": "scout", "scan_features": "pixels"}, plan)
    g = json.loads(traj.final_answer)
    assert not any(o["category"] == "others" for o in g["objects"])
    skim_prompt = [p for p in fake.prompts["vlm"] if "Segment Interval" in p][0]
    assert "Relation word guide" in skim_prompt and "Relation word guide" in a.answer_log["prompt_full"]
    ov = [s for s in traj.steps if s.action.function_name == "overview"][0]
    assert ov.extra["frame_times"][0] == 0.0 and ov.extra["frame_times"][-1] >= 39.0
    assert any(11 <= t <= 15 or 29 <= t <= 32 for t in ov.extra["frame_times"]), "no busy frame chosen"
    print("S5/S10/scout ok")
    print("ALL SMOKE TESTS PASSED")


if __name__ == "__main__":
    main()
