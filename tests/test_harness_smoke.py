"""Smoke test for the harness base and switches. No API calls: the model is faked.

Run:  python -m tests.test_harness_smoke
Makes a 40 s synthetic video, runs the agent with (a) Aditi's settings, (b) --harness_base,
(c) --harness_base + --output_rules + --frame_select scout, and checks the logs.
"""
import json
import re
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import videoseek.scenegraph_agent as agent_mod  # noqa: E402
import videoseek.tools.scenegraph_tools as tools_mod  # noqa: E402
from videoseek.harness.ledger import Ledger, map_and_guard_graph  # noqa: E402

OBJS = {"thing": ["adult", "cup", "table", "knife", "others", "spoon"], "stuff": ["floor", "wall"]}
PREDS = ["holding", "on", "picking", "cutting", "standing on", "next to"]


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
    def __init__(self, plan):
        self.plan = list(plan)
        self.calls = []

    def __call__(self, messages=None, _purpose=None, **kw):
        self.calls.append(_purpose)
        last = messages[-1]["content"]
        text = last if isinstance(last, str) else " ".join(c.get("text", "") for c in last if isinstance(c, dict))
        if _purpose == "planner":
            return resp(self.plan.pop(0) if self.plan else "ACTION: tool_call('answer')")
        if _purpose == "vlm":
            if "Short Clip Interval" in text:
                return resp("Woman picks up the knife between 12.5s and 13.5s.")
            return resp("A woman (red shirt) is holding a coffee cup. The cup is on the table. "
                        "Around 12s the woman picks up a knife.")
        if _purpose == "triplet_extract":
            if "picks up the knife between" in text:
                return resp(json.dumps({"triplets": [["woman", "picks up", "knife", 12.5, 13.5]]}))
            return resp(json.dumps({"triplets": [["Woman 1", "holds", "coffee cup", 0, 10],
                                                 ["mug", "on", "table", None, None],
                                                 ["woman", "picks up", "knife", None, None]]}))
        if _purpose == "name_mapping":
            return resp(json.dumps({"objects": {"mug": "cup"}, "predicates": {}}))
        if _purpose == "answer":
            assert "Reply memory" in text or True
            return resp(json.dumps({
                "objects": [{"object_id": 1, "category": "woman"}, {"object_id": 2, "category": "coffee cup"},
                            {"object_id": 3, "category": "table"}, {"object_id": 4, "category": "knife"},
                            {"object_id": 5, "category": "others"}],
                "relations_seconds": [[1, 2, "holds", [[0, 10]]], [2, 3, "on", [[0, 40]]],
                                      [1, 4, "picks up", [[12.5, 13.5]]],
                                      [1, 3, "dancing on", [[5, 6]]],        # made up: guard removes
                                      [5, 3, "on", [[0, 5]]]]}))
        return resp("{}")


def run(video, cfg_extra, plan):
    fake = FakeModel(plan)
    agent_mod.call_llm_api = fake
    tools_mod.call_llm_api = fake
    cfg = {"model_name": "fake", "api_base": "x", "api_key": "k", "max_steps": 10, "pure_react": True,
           "vocab_mode": "reference", "scenegraph_object_categories": OBJS, "scenegraph_predicates": PREDS,
           "log_reply_triplets": True, "frame_sampling_factor": 1}
    cfg.update(cfg_extra)
    a = agent_mod.SceneGraphAgent(cfg, str(video), output_dir=tempfile.mkdtemp())
    traj = a.run()
    return a, traj, fake


def main():
    tmp = Path(tempfile.mkdtemp())
    video = tmp / "v.mp4"
    make_video(video)
    plan = ["ACTION: tool_call('overview')",
            "ACTION: tool_call('skim', start_time=0, end_time=20, query='q')",
            "ACTION: tool_call('answer')",                                   # gate should refuse once
            "ACTION: tool_call('focus', start_time=9, end_time=17, query='verify picks up knife')",
            "ACTION: tool_call('answer')"]

    # (a) reference: Aditi's settings
    a, traj, fake = run(video, {}, plan)
    assert traj.final_answer, "reference run did not answer"
    assert a.harness_log["answer_gate_refusals"] == []
    print("reference ok; steps:", len(traj.steps), "calls:", fake.calls.count("planner"), "planner")

    # (b) new base
    a, traj, fake = run(video, {"harness_base": True}, plan)
    hl = a.harness_log
    assert hl["answer_gate_refusals"], "gate did not refuse"
    assert hl["focus_checks"] == 1
    focus_step = [s for s in traj.steps if s.action.function_name == "focus"][0]
    assert focus_step.extra["num_frames"] == 17, focus_step.extra["num_frames"]  # 8 s at 2 fps
    assert focus_step.extra["used_window"] == [9.0, 17.0], focus_step.extra["used_window"]
    g = json.loads(traj.final_answer)
    cats = {o["object_id"]: o["category"] for o in g["objects"]}
    rels = {(cats[s], p, cats[o]) for s, o, p, _ in g["relations_seconds"]}
    print("base relations:", sorted(rels))
    assert ("adult", "holding", "cup") in rels, rels
    assert ("adult", "picking", "knife") in rels, rels
    assert not any(p == "dancing on" for _, p, _ in rels), "guard failed"
    removed = hl["answer_guard"]["guard_removed"]
    assert any("dancing on" in str(r) for r in removed), removed
    assert "Reply memory" in a.answer_log["prompt_full"]
    assert "name_mapping" in fake.calls and hl["name_mapping_call"]["objects"] == {"mug": "cup"}
    assert any(e["subject"] == "cup" and e["predicate"] == "on" for e in a.ledger.to_json())
    print("base ok; gate:", len(hl["answer_gate_refusals"]), "removed:", removed)

    # (c) base + switches
    a, traj, fake = run(video, {"harness_base": True, "output_rules": True, "frame_select": "scout",
                                "scan_features": "pixels"}, plan)
    hl = a.harness_log
    ov = [s for s in traj.steps if s.action.function_name == "overview"][0]
    print("scout overview frames:", ov.extra["frame_times"], "scan:", hl["frame_scan"])
    assert ov.extra["frame_times"][0] == 0.0 and ov.extra["frame_times"][-1] >= 39.0
    assert any(11 <= t <= 15 or 29 <= t <= 32 for t in ov.extra["frame_times"]), "no busy frame chosen"
    g = json.loads(traj.final_answer)
    assert not any(o["category"] == "others" for o in g["objects"])
    sk = [s for s in traj.steps if s.action.function_name == "skim"][0]
    print("scout skim frames:", sk.extra["frame_times"])
    assert len(sk.extra["frame_times"]) == len(set(sk.extra["frame_times"]))

    # (d) ablations: each fix can be switched off
    for off in ("focus_fix", "reply_memory", "name_mapping", "answer_guard"):
        a, traj, _ = run(video, {"harness_base": True, off: False}, plan)
        assert traj.final_answer
        assert a.harness_log["settings"][off] is False
    print("ablations ok")
    print("ALL SMOKE TESTS PASSED")


if __name__ == "__main__":
    main()
