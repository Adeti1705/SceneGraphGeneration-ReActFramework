"""Smoke test for harness version 5. No API calls: the model is faked.

Run:  python -m tests.test_harness_smoke
Makes a 40 s synthetic video and runs the agent with (a) Aditi's settings (ref, unchanged),
(b) --base_v5, (c) v5 without the never-seen-together check, (d) v5 + S4 (new rules),
(e) v5 + photo choice from a score file (S7/S8) and the fallback when the file is missing,
(f) scout photos, and unit checks of the check, the photo planner and the replay tool.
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
from videoseek.harness.frames import plan_times_scores  # noqa: E402
from videoseek.harness.post import postprocess_graph, seen_together, text_stems  # noqa: E402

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
        if _purpose == "triplet_extract_batch":
            obs = []
            for part in text.split("### Observation ")[1:]:
                if "picks up the knife between" in part:
                    obs.append([["woman", "picks up", "knife", 12.5, 13.5]])
                elif "holding a coffee cup" in part:
                    obs.append([["Woman 1", "holds", "coffee cup", 0, 10], ["cup", "on", "table", None, None],
                                ["woman", "picks up", "knife", 12, 14]])
                else:
                    obs.append([["adult", "holding", "cup", None, None], ["cup", "on", "table", None, None]])
            return resp(json.dumps({"observations": [{"id": i + 1, "triplets": t} for i, t in enumerate(obs)]}))
        if _purpose == "focus_check":
            if "dancing on" in text:
                return resp("VISIBLE: no\nFIRST: none\nLAST: none")
            return resp("VISIBLE: yes\nFIRST: 12.0\nLAST: 13.0")
        if _purpose == "answer":
            return resp(json.dumps({
                "objects": [{"object_id": 1, "category": "woman"}, {"object_id": 2, "category": "coffee cup"},
                            {"object_id": 3, "category": "table"}, {"object_id": 4, "category": "knife"},
                            {"object_id": 5, "category": "others"}, {"object_id": 6, "category": "spoon"}],
                "relations_seconds": [[1, 2, "holds", [[0, 10]]], [2, 3, "on", [[0, 20]]],
                                      [1, 4, "picks up", [[12.5, 13.5]]],
                                      [1, 3, "dancing on", [[5, 6]]],        # made up, but woman + table were seen together
                                      [5, 3, "on", [[0, 5]]],                # "others" never in a reply
                                      [1, 6, "holding", [[20, 22]]]]}))      # spoon never in a reply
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


def test_units(tmp):
    # never-seen-together check on its own
    replies = ["A woman is holding a coffee cup. The cup is on the table.", "The adult picks up knives."]
    st = [text_stems(r) for r in replies]
    assert seen_together("woman", "table", st) and seen_together("adult", "knife", st)
    assert not seen_together("woman", "knife", st) and not seen_together("woman", "spoon", st)
    g = {"objects": [{"object_id": 1, "category": "woman"}, {"object_id": 2, "category": "table"},
                     {"object_id": 3, "category": "knife"}],
         "relations_seconds": [[1, 2, "next to", [[0, 4]]], [1, 3, "holding", [[1, 2], [1.5, 3]]]]}
    out, rep = postprocess_graph(json.loads(json.dumps(g)), replies, duration=10, seen_check=True)
    assert [r[2] for r in out["relations_seconds"]] == ["next to"] and rep["never_seen_together"] == [["woman", "holding", "knife"]]
    out, rep = postprocess_graph(json.loads(json.dumps(g)), replies, duration=10, seen_check=False)
    assert out["relations_seconds"][1][3] == [[1.0, 3.0]], "overlapping spans are merged, never widened"
    out, rep = postprocess_graph(json.loads(json.dumps(g)), [], duration=10, seen_check=True)
    assert len(out["relations_seconds"]) == 2, "no reply text: nothing removed"
    # photo planner from scores: matched budget, both ends, two photos around each peak
    times = [i + 0.5 for i in range(40)]
    score = [0.05] * 40
    score[12], score[30] = 0.9, 0.7
    sel, info = plan_times_scores({"times": times, "score": score}, 0.0, 39.9, 8)
    assert len(sel) == 8 and sel[0] == 0.0 and sel[-1] == 39.9, sel
    assert any(abs(t - 12.0) < 1e-6 for t in sel) and any(abs(t - 30.0) < 1e-6 for t in sel) and any(abs(t - 31.0) < 1e-6 for t in sel), sel
    sel, _ = plan_times_scores({"times": times, "score": [0.1] * 40}, 0.0, 39.9, 6)
    assert len(sel) == 6, sel                      # flat scores: coverage + gap filling only
    print("units ok")


def main():
    tmp = Path(tempfile.mkdtemp())
    test_units(tmp)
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
    assert a.harness_log["post"] is None and a.harness_log["settings"]["base_v5"] is False
    assert "Direction:" not in a.answer_log["prompt_full"], "ref answer prompt changed"
    ov = [s for s in traj.steps if s.action.function_name == "overview"][0]
    assert ov.extra["num_frames"] == 6, ov.extra["num_frames"]
    r = rels_of(traj)
    assert r[("woman", "picks up", "knife")] == [[12.5, 13.5]] and ("spoon" in str(r)), r
    ref_calls = len(fake.calls)
    print("ref ok; calls:", ref_calls, fake.calls)

    # Same observations, tool contract and budget, separate opt-in wording.
    revised, revised_traj, model = run(video, {"base_v5": True, "prompt_version": "v6"}, plan)
    assert revised.messages[0]["role"] == "system"
    assert "Choose one tool" in revised.messages[0]["content"]
    assert revised.harness_log["settings"]["prompt_version"] == "v6"
    overview, skim, focus = model.prompts["vlm"]
    assert "Map the main phases" in overview
    assert "Priority question: q" in skim and "these same frames" in skim
    assert "Resolve only" in focus and "verify picks up knife" in focus
    assert "Use existing integer IDs" in model.prompts["answer"][0]
    assert "RELATIONS:" not in skim and revised_traj.final_answer
    print("revised prompts ok")

    # (b) version 5 base
    a, traj, fake = run(video, {"base_v5": True}, plan)
    assert fake.calls == model.calls
    assert a.harness_log["frames_sent"] == revised.harness_log["frames_sent"]
    assert "Map the main phases" not in fake.prompts["vlm"][0]
    hl = a.harness_log
    assert not any(c.startswith("triplet_extract") for c in fake.calls), fake.calls
    assert len(fake.calls) == ref_calls - 3, (len(fake.calls), ref_calls)
    ov = [s for s in traj.steps if s.action.function_name == "overview"][0]
    assert ov.extra["num_frames"] == 8, ov.extra["num_frames"]
    assert "Direction:" in a.answer_log["prompt_full"] and "'adult holding cup'" in a.answer_log["prompt_full"]
    tool_msgs = [m["content"] for m in a.messages if m.get("role") == "tool"]
    assert any("Focus looked only at 9.0s to 13.0s (you asked for 9.0s to 17.0s" in m for m in tool_msgs)
    assert hl["focus_clipped"] == 1 and any("cut to its first 4s" in p for p in fake.prompts["planner"])
    r = rels_of(traj)
    assert r[("woman", "picks up", "knife")] == [[12.5, 13.5]], r        # times exactly as answered
    assert r[("woman", "holds", "coffee cup")] == [[0.0, 10.0]], r
    assert ("woman", "holding", "spoon") not in r and ("others", "on", "table") not in r, r
    assert ("woman", "dancing on", "table") in r, "seen together once is enough: kept"
    assert sorted(map(tuple, hl["post"]["never_seen_together"])) == [("others", "on", "table"), ("woman", "holding", "spoon")]
    assert "graph_before_harness_post" in a.answer_log and len(a.reply_texts) == 3
    print("v5 base ok; calls:", len(fake.calls), "removed:", hl["post"]["never_seen_together"])

    # (c) v5 without the check
    a, traj, fake = run(video, {"base_v5": True, "seen_check": False}, plan)
    assert ("woman", "holding", "spoon") in rels_of(traj) and a.harness_log["post"] is None
    print("v5 no check ok")

    # (d) v5 + S4 new rules: short actions only, exact photo times, drop only on "no"
    a, traj, fake = run(video, {"base_v5": True, "focus_check": 2}, plan)
    hl = a.harness_log
    assert fake.calls.count("focus_check") == 2, fake.calls
    assert "planner" not in fake.calls[fake.calls.index("answer"):], "checks must not call the planner"
    acts = {tuple(c["relation"]): c for c in hl["post"]["focus_checks"]}
    assert set(acts) == {("woman", "dancing on", "table"), ("woman", "picks up", "knife")}, acts.keys()
    assert acts[("woman", "dancing on", "table")]["action"] == "dropped relation"
    assert acts[("woman", "picks up", "knife")]["action"] == "re-timed"
    r = rels_of(traj)
    assert ("woman", "dancing on", "table") not in r
    assert r[("woman", "picks up", "knife")] == [[12.0, 13.0]], r           # exact photos, no padding
    assert hl["frames_sent_focus_checks"] == 24
    print("v5 + S4 ok")

    # (e) v5 + photos from a score file (S7 / S8), and the fallback when it is missing
    sdir = tmp / "scores"
    sdir.mkdir()
    b = [0.05] * 40
    b[12], b[30] = 0.9, 0.8
    (sdir / "v.json").write_text(json.dumps({"video_id": "v", "fps": 1, "t0": 0.5, "boundary": b, "source": "test"}))
    a, traj, fake = run(video, {"base_v5": True, "frame_select": "scores", "frame_scores_dir": str(sdir)}, plan)
    ov = [s for s in traj.steps if s.action.function_name == "overview"][0]
    ft = ov.extra["frame_times"]
    assert ov.extra["num_frames"] == 8 and ft[0] == 0.0 and ft[-1] >= 39.0, ft
    assert any(11.5 <= t <= 13.5 for t in ft) and any(29.0 <= t <= 31.5 for t in ft), ft
    sk = [s for s in traj.steps if s.action.function_name == "skim"][0]
    assert sk.extra["num_frames"] == 8 and any(11.5 <= t <= 13.5 for t in sk.extra["frame_times"]), sk.extra["frame_times"]
    fc = [s for s in traj.steps if s.action.function_name == "focus"][0]
    assert fc.extra["num_frames"] == 8, "focus photos unchanged"
    assert a.harness_log["frame_scan"]["method"] == "scores" and not a.harness_log["frame_scan"]["missing"]
    a, traj, fake = run(video, {"base_v5": True, "frame_select": "scores", "frame_scores_dir": str(tmp / "none")}, plan)
    assert a.harness_log["frame_scan"]["missing"] and traj.final_answer
    ov = [s for s in traj.steps if s.action.function_name == "overview"][0]
    assert ov.extra["num_frames"] == 8
    print("v5 + score-file photos ok:", ft)

    # (f) scout photos (S7 starting point)
    a, traj, fake = run(video, {"base_v5": True, "frame_select": "scout", "scan_features": "pixels"}, plan)
    ov = [s for s in traj.steps if s.action.function_name == "overview"][0]
    assert ov.extra["frame_times"][0] == 0.0 and ov.extra["frame_times"][-1] >= 39.0
    assert any(11 <= t <= 15 or 29 <= t <= 32 for t in ov.extra["frame_times"]), "no busy frame chosen"
    print("scout ok")
    # S7 dev80: both arms use eight photos and the same uniform focus.
    from tools.s7.extract import activity
    from videoseek.harness.dino import probabilities, sample
    patches = np.zeros((4, 8, 2), dtype=float)
    patches[:, :, 0] = 1
    assert not activity(patches).any()
    patches[2:, 0] = [0, 1]
    assert list(activity(patches) > 0) == [False, True, True, False]
    assert np.allclose(probabilities([0, 0], "skim"), [.5, .5])
    assert np.allclose(probabilities([0, 1], "overview"), [.325, .675])
    assert np.allclose(probabilities([0, 1], "skim"), [.125, .875])
    scan = dict(video_id="v", times=list(range(40)), score=b, frames=400,
                source="facebook/dinov2-small", tau=0.1)
    assert list(sample(scan, 10, 400, 1, 1.2, "skim")) == [10, 11, 12]
    # Sequential temporal novelty prevents clumping on a single extreme spike.
    spiky = [0.0] * 40
    spiky[20] = 100.0
    spiky_scan = dict(video_id="v", times=list(range(40)), score=spiky, frames=400,
                      source="facebook/dinov2-small", tau=0.1)
    spiky_picks = sample(spiky_scan, 10, 400, 0.0, 39.9, "skim") / 10.0
    assert len(spiky_picks) == 8 and (spiky_picks[-1] - spiky_picks[0]) > 15.0, spiky_picks
    (sdir / "v.json").write_text(json.dumps(scan))
    np.savez_compressed(sdir / "v.cls.npz", cls=np.eye(40, 8, dtype=np.float16))
    results = []
    for method in ("uniform8", "dino8", "dino8"):
        a, traj, fake = run(video, {"base_v5": True, "frame_select": method,
                                   "frame_scores_dir": str(sdir)}, plan)
        shots = {s.action.function_name:s.extra["frame_times"] for s in traj.steps
                 if s.action.function_name in ("overview", "skim", "focus")}
        assert len(shots) == 3 and all(len(set(t)) == 8 for t in shots.values()), shots
        results.append(shots)
    assert results[1] == results[2]
    assert results[0]["focus"] == results[1]["focus"]
    assert all(results[0][k] != results[1][k] for k in ("overview","skim"))
    print("ALL SMOKE TESTS PASSED")


if __name__ == "__main__":
    main()
