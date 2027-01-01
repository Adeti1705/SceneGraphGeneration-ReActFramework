"""Smoke test for version 7 (the informed agent). No API calls: the model is faked.

Run:  python -m tests.test_v7
Checks: (a) the notebook rules on the walkthrough's numbers (video 1155), (b) a full run on a 40 s
synthetic video: only "look" calls (no planner, no answer call), the frames it reports become
notebook marks, the code builds the spans, the budget is respected, every look is logged with its
notebook; (c) a broken JSON reply is repaired once; (d) windows are clipped and fitted to the budget.
"""
import json
import re
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import videoseek.v7.agent as v7  # noqa: E402
from videoseek.v7.notebook import Notebook  # noqa: E402
from tests.test_harness_smoke import OBJS, PREDS, make_video  # noqa: E402


def resp(text):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text))], usage=None)


def frame_times(prompt):
    return [float(x) for x in re.findall(r"Image \d+: t = ([0-9.]+) s", prompt)]


def truth(t):
    """The synthetic video: an adult holds a cup from 12 to 14 s and picks it at 30-31 s;
    the cup is on the table and the adult stands on the floor the whole time."""
    acts = []
    if 12.0 <= t <= 14.0:
        acts.append(["E1", "holding", "E2"])
    if 30.0 <= t <= 31.0:
        acts.append(["E1", "picking", "E2"])
    return {"t": round(t, 1), "visible": ["E1", "E2", "E3", "E4"],
            "states": [["E2", "on", "E3"], ["E1", "standing on", "E4"]], "actions": acts, "unclear": []}


class FakeV7:
    def __init__(self, broken_first=False):
        self.calls, self.prompts, self.broken_first = [], [], broken_first

    def __call__(self, messages=None, _purpose=None, **kw):
        self.calls.append(_purpose)
        user = messages[-1]["content"]
        text = user if isinstance(user, str) else " ".join(c.get("text", "") for c in user if isinstance(c, dict))
        self.prompts.append(text)
        if _purpose == "v7_repair":
            return resp(json.dumps(self._overview(self._last_times)))
        ts = frame_times(text)
        if _purpose == "v7_overview":
            self._last_times = ts
            if self.broken_first:
                return resp("Here is what I see: E1 is an adult... (no JSON)")
            return resp(json.dumps(self._overview(ts)))
        if _purpose == "v7_look":
            return resp(json.dumps({"new_entities": [], "frames": [truth(t) for t in ts], "accept": [],
                                    "next": {"action": "answer", "why": "nothing open"}}))
        raise AssertionError(f"unexpected call {_purpose}")

    def _overview(self, ts):
        return {"new_entities": [{"id": "E1", "category": "adult", "looks": "person"},
                                 {"id": "E2", "category": "cup", "looks": "red cup"},
                                 {"id": "E3", "category": "table", "looks": ""},
                                 {"id": "E4", "category": "floor", "looks": ""}],
                "frames": [truth(t) for t in ts], "accept": [],
                "next": {"action": "look", "why": "check the two busy moments",
                         "windows": [{"start": 11.0, "end": 15.0, "frames": 9, "question": "When does E1 hold E2?"},
                                     {"start": 29.0, "end": 32.0, "frames": 7, "question": "When does E1 pick E2?"},
                                     {"start": -5, "end": 0.2, "frames": 50, "question": "clipped window"}]}}


def run(video, fake, extra=None):
    v7.call_llm_api = fake
    cfg = {"model_name": "fake", "api_base": "x", "api_key": "k", "vocab_mode": "reference",
           "scenegraph_object_categories": OBJS, "scenegraph_predicates": PREDS, "scan_features": "pixels",
           "v7": True, "v7_looks": 4, "v7_frame_budget": "auto", "v7_max_frames_per_look": 32}
    cfg.update(extra or {})
    a = v7.InformedAgentV7(cfg, str(video), output_dir=tempfile.mkdtemp())
    return a, a.run()


def spans_of(traj):
    g = json.loads(traj.final_answer)
    cats = {o["object_id"]: o["category"] for o in g["objects"]}
    return {(cats[s], p, cats[o]): sp for s, o, p, sp in g["relations_seconds"]}


def tiou(a, b):
    inter = sum(max(0, min(x2, y2) - max(x1, y1)) for x1, x2 in a for y1, y2 in b)
    union = sum(x2 - x1 for x1, x2 in a) + sum(y2 - y1 for y1, y2 in b) - inter
    return inter / union if union > 0 else 0


def test_notebook_rules():
    """The walkthrough's numbers (video 1155, 86.6 s)."""
    nb = Notebook(86.6)
    nb.add_entities([{"id": "E1", "category": "child"}, {"id": "E2", "category": "dog"}, {"id": "E4", "category": "floor"}], 1)
    backbone = [0, 7.9, 15.7, 23.6, 31.5, 39.4, 47.2, 55.1, 63.0, 70.9, 78.7, 86.6]
    fr = lambda t, acts, sit=True: {"t": t, "visible": ["E1", "E2", "E4"],  # noqa: E731
                                    "states": [["E2", "lying on", "E4"]] + ([["E1", "sitting on", "E4"]] if sit else []),
                                    "actions": acts}
    acts1 = {23.6: [["E1", "shaking hand with", "E2"]], 78.7: [["E1", "caressing", "E2"]]}
    look1 = [fr(t, acts1.get(t, []), sit=(t != 78.7)) for t in backbone]
    nb.add_look(look1, backbone, 1)
    p = {k[1]: nb.pieces(k) for k in nb.order}
    # Rule 3: the one-frame paw shake is kept: half-way to the neighbouring frames 15.7 and 31.5 (no limit)
    assert p["shaking hand with"] == [dict(p["shaking hand with"][0], start=19.65, end=27.55)], p["shaking hand with"]
    assert p["shaking hand with"][0]["status"] == "seen once"
    # Rule 2: a state seen in every frame runs edge to edge
    assert (p["lying on"][0]["start"], p["lying on"][0]["end"]) == (0.0, 86.6)
    # look 2: window 35.0-39.0 (touching) and 77.5-81.5 (leaning over: not sitting)
    w1 = [35.0, 35.8, 36.6, 37.4, 38.2, 39.0]
    w2 = [77.5, 78.3, 79.1, 79.9, 80.7, 81.5]
    look2 = [fr(t, [["E1", "touching", "E2"]] if 35.8 <= t <= 38.2 else []) for t in w1]
    look2 += [fr(t, [["E1", "caressing", "E2"]] if 78.3 <= t <= 80.7 else [], sit=not (78.3 <= t <= 80.7)) for t in w2]
    nb.add_look(look2, w1 + w2, 2)
    p = {k[1]: nb.pieces(k) for k in nb.order}
    touch = p["touching"][0]
    assert (touch["start"], touch["end"], touch["status"]) == (35.4, 38.6, "confirmed"), touch    # Rule 1
    sit = [(x["start"], x["end"]) for x in p["sitting on"]]
    assert sit == [(0.0, 77.9), (81.1, 86.6)], sit                                              # Rule 2 with a break
    car = p["caressing"][0]
    assert (car["start"], car["end"]) == (77.9, 81.1), car
    # a relation first seen in look 2 gets "no" marks in the look-1 frames too
    assert nb.marks[("E1", "touching", "E2")][31.5] == "no"
    # the open list: the paw shake (seen once) until accepted
    assert [x[0] for x in nb.open_items()] == [nb.rid(("E1", "shaking hand with", "E2"))]
    nb.accept([{"id": nb.rid(("E1", "shaking hand with", "E2")), "why": "a paw shake is short"}], 2)
    assert nb.open_items() == [] and "ACCEPTED" in nb.render()
    g = nb.to_graph()
    assert len(g["objects"]) == 3 and all(s2 > s1 for r in g["relations_seconds"] for s1, s2 in r[3])
    # the optional limit (--v7_action_cap 3): at most 3 s on each side
    nb3 = Notebook(86.6, action_cap=3.0)
    nb3.add_entities([{"id": "E1", "category": "child"}, {"id": "E2", "category": "dog"}, {"id": "E4", "category": "floor"}], 1)
    nb3.add_look(look1, backbone, 1)
    paw = nb3.pieces(("E1", "shaking hand with", "E2"))[0]
    assert (paw["start"], paw["end"]) == (20.6, 26.6), paw
    print("notebook rules ok")


def test_windows(a):
    a.frames_used, a.looks_used = a.frames_max - 10, 1
    wins, notes = a._plan_windows({"windows": [{"start": 50, "end": 60, "frames": 8}, {"start": 1, "end": 5, "frames": 8},
                                               {"start": "x"}]})
    assert sum(w["frames"] for w in wins) <= 10 and all(w["end"] <= a.t_last for w in wins), (wins, notes)
    assert any("budget" in n for n in notes) and any("no usable start" in n for n in notes), notes
    print("window fitting ok:", [(w["start"], w["end"], w["frames"]) for w in wins])


def test_report(tmp, a, traj):
    """Save the run like evaluate_scenegraph.py does, then write the readable report."""
    from videoseek.interpretability_log import build_video_info
    import tools.v7.steps_report as rep
    run = tmp / "run"
    d = run / "vidor" / "syn"
    d.mkdir(parents=True)
    td = traj.to_dict()
    (d / "trajectory.json").write_text(json.dumps(td))
    (d / "harness_log.json").write_text(json.dumps(a.harness_log))
    (d / "video_info.json").write_text(json.dumps(build_video_info("syn", "vidor", a.video_meta, td, 1.0, "answered")))
    g = json.loads(traj.final_answer)
    (d / "scenegraph_raw.json").write_text(json.dumps(g))
    gt = [{"ground_truth": {"subject": "adult", "predicate": "holding", "object": "cup", "spans": [[12.0, 14.0]]}},
          {"ground_truth": {"subject": "cup", "predicate": "on", "object": "table", "spans": [[0.0, 40.0]]}},
          {"ground_truth": {"subject": "adult", "predicate": "opening", "object": "door", "spans": [[5.0, 7.0]]}}]
    (d / "relation_diagnostics.json").write_text(json.dumps(gt))
    (d / "evaluation.json").write_text(json.dumps({"lenient": {"0.5": {"recall": 0.67, "precision": 0.5}}, "0.5": {"recall": 0.67}}))
    (run / "config_used.json").write_text(json.dumps({"model_name": "fake", "v7_looks": 4, "v7_frame_budget": "auto", "api_keys": "***REDACTED***"}))
    out = tmp / "results"
    sys.argv = ["steps_report", "--run", str(run), "--out", str(out)]
    rep.main()
    md = (out / "videos" / "vidor" / "syn" / "steps.md").read_text()
    for part in ("Step 1. The code measures the change", "## Look 1 (overview)", "## Look 2 (look)",
                 "What the agent reported for each frame", "Notebook after look 2", "The code builds the scene graph",
                 "Score against the human labels", "**Right: 2 of 3.**"):
        assert part in md, part
    # a second video right after it is "scores only" (full record = every 3rd video)
    import shutil
    shutil.copytree(d, run / "vidor" / "syn2")
    sys.argv = ["steps_report", "--run", str(run), "--out", str(tmp / "results2")]
    rep.main()
    r2 = tmp / "results2" / "videos" / "vidor"
    assert (r2 / "syn" / "steps.md").is_file() and (r2 / "syn" / "trajectory.json").is_file()
    assert not (r2 / "syn2" / "steps.md").exists() and not (r2 / "syn2" / "trajectory.json").exists()
    assert (r2 / "syn2" / "evaluation.json").is_file()
    readme = (out / "README.md").read_text()
    assert "[syn](videos/vidor/syn/steps.md)" in readme and (out / "videos/vidor/syn/harness_log.json").is_file()
    print("steps report ok:", len(md.splitlines()), "lines for one video")


def main():
    tmp = Path(tempfile.mkdtemp())
    video = tmp / "syn.mp4"
    make_video(video)
    test_notebook_rules()

    fake = FakeV7()
    a, traj = run(video, fake)
    assert fake.calls == ["v7_overview", "v7_look"], fake.calls          # no planner call, no answer call
    hl = a.harness_log
    looks = hl["v7"]["looks"]
    assert len(looks) == 2 and looks[0]["kind"] == "overview" and looks[1]["kind"] == "look"
    assert hl["frames_sent"] == looks[0]["num_frames"] + looks[1]["num_frames"] <= a.frames_max
    assert looks[1]["num_frames"] <= a.max_per_look
    w = looks[1]["windows"]
    assert [x["label"] for x in w] == ["A", "B", "C"] and w[2]["start"] == 0.0 and w[2]["frames"] == 10, w
    # the overview frames (0, 8, 16, 24, 32, 40 s) miss both actions; look 2 sees the notebook with the states
    assert "E2 on E3 (state)" in fake.prompts[1] and "holding" not in fake.prompts[1].split("NOTEBOOK")[1].split("BUDGET")[0]
    assert "CHANGE MAP" in fake.prompts[0] and "strong peaks" in fake.prompts[0]
    sp = spans_of(traj)
    assert tiou(sp[("adult", "holding", "cup")], [[12.0, 14.0]]) > 0.7, sp[("adult", "holding", "cup")]
    assert tiou(sp[("adult", "picking", "cup")], [[30.0, 31.0]]) > 0.5, sp[("adult", "picking", "cup")]
    assert sp[("cup", "on", "table")] == [[0.0, a.duration]], sp[("cup", "on", "table")]
    steps = traj.to_dict()["steps"]
    assert [s["action"]["function"] for s in steps] == ["overview", "look", "answer"]
    assert all("notebook_after" in s for s in steps) and steps[-1]["model_calls"] == []
    assert hl["v7"]["finish_reason"] == "agent answered" and a.answer_log["graph_after_cleanup"]["relations_seconds"]
    print("v7 run ok: calls", fake.calls, "frames", hl["frames_sent"], "of", a.frames_max,
          "| holding", sp[("adult", "holding", "cup")], "| picking", sp[("adult", "picking", "cup")])

    test_report(tmp, a, traj)

    fake = FakeV7(broken_first=True)
    a, traj = run(video, fake)
    assert fake.calls == ["v7_overview", "v7_repair", "v7_look"], fake.calls
    assert a.harness_log["v7"]["looks"][0]["repaired"] is True
    print("repair ok")

    fake = FakeV7()
    a, traj = run(video, fake, {"v7_looks": 1})
    assert fake.calls == ["v7_overview"] and a.harness_log["v7"]["finish_reason"] == "budget: no looks left"
    print("look budget ok")

    test_windows(a)
    print("ALL V7 TESTS PASSED")


if __name__ == "__main__":
    main()
