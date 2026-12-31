"""End-to-end test of the S8 frame scorer on small synthetic videos. No GPU, no downloads
(--fake_models stands in for CLIP / RAFT / OWLv2). Needs numpy, opencv and torch.

Run:  python s8_frame_scorer/tests/test_s8.py
Checks: labels in seconds from VidOR / PVSG / EPIC files (end frames handled right), sharded and
resumable features, staged training with saved weights per stage, the learned model beating
uniform, the shuffled-label check, the offline evaluation, and score files that the agent's
photo planner reads.
"""
import csv
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
S8 = HERE.parent
sys.path.insert(0, str(S8))

import labels as L  # noqa: E402
from common import load_agent_module  # noqa: E402

PY = sys.executable
RNG = np.random.default_rng(0)


def make_video(path, seconds, events, fps=10):
    """Grey video; each event (a, b) is a bright block with noise: its start and end are visible."""
    import cv2
    path.parent.mkdir(parents=True, exist_ok=True)
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (64, 48))
    for i in range(int(seconds * fps)):
        t = i / fps
        img = np.full((48, 64, 3), 60, np.uint8)
        for a, b in events:
            if a <= t < b:
                img[:, :] = (220, 200, 40)
                img[10:30, 10:40] = (RNG.random((20, 30, 3)) * 255).astype(np.uint8)
        w.write(img)
    w.release()


def events_for(seconds):
    ev, t = [], 2.0
    while t < seconds - 4:
        d = float(RNG.uniform(1.5, 6.0))
        ev.append((round(t, 1), round(min(seconds - 1, t + d), 1)))
        t += d + float(RNG.uniform(3, 8))
    return ev


def run(args):
    r = subprocess.run([PY, *map(str, args)], capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout[-3000:], r.stderr[-3000:])
        raise SystemExit(f"failed: {args[0]}")
    return r.stdout


def main():
    tmp = Path(tempfile.mkdtemp())
    fps = 10
    rows, pvsg_data = [], []
    vidor_ann = tmp / "vidor_ann"
    # VidOR-format videos: 14 train, 4 tune
    for k in range(18):
        vid = f"00{k // 10:02d}/{1000 + k}"
        secs = float(RNG.integers(25, 45))
        ev = events_for(secs)
        make_video(tmp / "vidor_video" / f"{vid}.mp4", secs, ev, fps)
        ann = {"video_id": vid.split("/")[1], "video_path": f"{vid}.mp4", "frame_count": int(secs * fps), "fps": fps,
               "width": 64, "height": 48, "subject/objects": [{"tid": 0, "category": "adult"}, {"tid": 1, "category": "cup"}],
               "relation_instances": [{"subject_tid": 0, "object_tid": 1, "predicate": "hold",
                                       "begin_fid": int(a * fps), "end_fid": int(b * fps)} for a, b in ev]}
        p = vidor_ann / "training" / f"{vid}.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(ann))
        rows.append({"dataset": "vidor", "video_id": vid, "role": "s8_train" if k < 14 else "tune", "reason": "",
                     "agent_tune": "1" if k == 14 else "0", "agent_test": "0", "source": "", "participant": "", "found_in": "",
                     "recording": vid, "clean": "1" if k >= 14 else ""})
    # PVSG-format videos (5 fps labels, inclusive ends): 6 train, 2 tune
    for k in range(8):
        vid = f"pv_{k}"
        secs = float(RNG.integers(25, 40))
        ev = events_for(secs)
        make_video(tmp / "pvsg" / "vidor" / "videos" / f"{vid}.mp4", secs, ev, fps)
        pvsg_data.append({"video_id": vid, "meta": {"fps": 5, "num_frames": int(secs * 5)},
                          "objects": [{"object_id": 1, "category": "adult"}, {"object_id": 2, "category": "ball"}],
                          "relations": [[1, 2, "kicking", [[int(round(a * 5)), int(round(b * 5)) - 1] for a, b in ev]],
                                        [1, 2, "next to", [[0, int(secs * 5) - 1]]]]})
        rows.append({"dataset": "pvsg", "video_id": vid, "role": "s8_train" if k < 6 else "tune", "reason": "",
                     "agent_tune": "0", "agent_test": "0", "source": "vidor", "participant": "", "found_in": "",
                     "recording": vid, "clean": "0" if k == 7 else ("1" if k >= 6 else "")})
    pj = tmp / "pvsg.json"
    pj.write_text(json.dumps({"objects": {"thing": ["adult", "ball", "cup"], "stuff": []}, "relations": ["kicking", "next to"],
                              "data": pvsg_data}))
    # EPIC-format: 2 train videos
    epic_dir = tmp / "epic_ann"
    epic_dir.mkdir()
    with open(epic_dir / "EPIC_100_train.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["narration_id", "participant_id", "video_id", "start_timestamp", "stop_timestamp", "verb", "noun"])
        for k in range(2):
            vid = f"P90_{k:02d}"
            secs = 40.0
            ev = events_for(secs)
            make_video(tmp / "epic" / "P90" / "videos" / f"{vid}.MP4", secs, ev, fps)
            for j, (a, b) in enumerate(ev):
                w.writerow([f"{vid}_{j}", "P90", vid, f"00:00:{a:05.2f}", f"00:00:{b:05.2f}", "open", "fridge"])
            rows.append({"dataset": "epic", "video_id": vid, "role": "s8_train", "reason": "", "agent_tune": "0",
                         "agent_test": "0", "source": "", "participant": "P90", "found_in": "", "recording": vid, "clean": ""})
    man = tmp / "manifest_final.csv"
    with open(man, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    run([S8 / "freeze.py", "--splits", tmp])
    fz = tmp / "frozen.json"

    # labels: seconds, end frames
    out = tmp / "out"
    print(run([S8 / "labels.py", "--manifest", man, "--pvsg_json", pj, "--vidor_ann", vidor_ann, "--epic_dir", epic_dir,
               "--out", out / "labels.jsonl", "--frozen", fz]).strip())
    lab = L.load_labels(out / "labels.jsonl")
    assert len(lab) == 28, len(lab)
    v0 = json.loads((vidor_ann / "training" / "0000/1000.json").read_text())["relation_instances"][0]
    r0 = lab[("vidor", "0000/1000")]["relations"][0]
    assert abs(r0[3] - v0["begin_fid"] / fps) < 1e-6 and abs(r0[4] - v0["end_fid"] / fps) < 1e-6, (r0, v0)
    p0 = pvsg_data[0]["relations"][0][3][0]
    rp = lab[("pvsg", "pv_0")]["relations"][0]
    assert abs(rp[3] - p0[0] / 5) < 1e-6 and abs(rp[4] - (p0[1] + 1) / 5) < 1e-6, (rp, p0)
    y = L.targets([["a", "next to", "b", 2.0, 4.0], ["a", "kicking", "b", 10.2, 30.0]], 40.0)
    assert y.shape == (40, 3) and y[2, 0] > 0.8 and y[10, 0] > 0.8 and y[20, 0] < 0.01
    assert y[2, 1] == 1.0 and y[2, 2] == 0.0 and y[15, 2] == 1.0 and y[15, 1] == 0.0, "short / active / spatial"
    # SVG2test labels straight from a PVSG-layout file (Aditi's svg2test_gt.json)
    sv = tmp / "svg2test_gt.json"
    sv.write_text(json.dumps({"dataset_name": "svg2test", "data": [{"video_id": "1016_8J41CsGYhNI", "meta": {"fps": 6, "num_frames": 60},
        "objects": [{"object_id": 1, "category": "girl"}, {"object_id": 2, "category": "kite"}],
        "relations": [[1, 2, "flying", [[12, 23]]]]}]}))
    got = L.read_labels_any(sv)["1016_8J41CsGYhNI"]
    assert abs(got[0] - 10.0) < 1e-6 and got[1][0][3] == 2.0 and abs(got[1][0][4] - 4.0) < 1e-6, got
    print("labels ok")

    # the near-duplicate check reads real video files (OpenCV, no decord)
    import dedup as D
    ph = D.read_photos(tmp / "vidor_video" / "0000/1000.mp4", [0.25, 0.5, 0.75])
    assert len(ph) == 3 and ph[0].shape == (48, 64, 3), [p.shape for p in ph]
    print("dedup photo reading ok")

    # features: 2 shards, then resume
    roots = ["--root", f"vidor={tmp / 'vidor_video'}", "--root", f"pvsg={tmp / 'pvsg'}", "--root", f"epic={tmp / 'epic'}"]
    feats = out / "features"
    for i in range(2):
        print(run([S8 / "features.py", "--manifest", man, *roots, "--out", feats, "--shard", i, "--num_shards", 2,
                   "--fake_models"]).splitlines()[0])
    files = sorted(feats.glob("*/*.npz"))
    assert len(files) == 28, len(files)
    assert "0 to do" in run([S8 / "features.py", "--manifest", man, *roots, "--out", feats, "--fake_models"])
    z = np.load(feats / "vidor" / "0000_1000.npz")
    T = len(z["times"])
    assert z["clip"].shape == (T, 512) and z["motion"].shape == (T, 7) and z["objects"].shape == (T, 13) and z["structure"].shape == (T, 5)
    assert T == int(np.ceil(float(z["duration"]))), (T, float(z["duration"]))
    print("features ok:", T, "seconds in video 0000/1000")

    # staged training: weights per stage
    models = out / "models"
    print(run([S8 / "train.py", "--labels", out / "labels.jsonl", "--features", feats, "--out", models, "--frozen", fz,
               "--stages", "vidor:50,vidor:100,pvsg:100,epic:100", "--steps", 300, "--eval_every", 100,
               "--batch", 16, "--device", "cpu"]).splitlines()[-6:])
    for name in ("stage_01_vidor50", "stage_02_vidor100", "stage_03_pvsg100", "stage_04_epic100"):
        assert (models / name / "model.pt").is_file(), name
    m1 = json.loads((models / "stage_01_vidor50" / "metrics.json").read_text())
    m4 = json.loads((models / "stage_04_epic100" / "metrics.json").read_text())
    assert m1["config"]["train_videos"] == {"vidor": 7}, m1["config"]["train_videos"]
    assert m4["config"]["train_videos"] == {"vidor": 14, "pvsg": 6, "epic": 2}, m4["config"]["train_videos"]
    ap_b = m4["tune_ap"]["boundary"]["macro"]
    print("stage 4 tuning boundary AP:", round(ap_b, 3))
    assert ap_b > 0.4, "the model should find the visible starts and ends"
    # shuffled labels: must be worse
    run([S8 / "train.py", "--labels", out / "labels.jsonl", "--features", feats, "--out", models, "--stages",
         "vidor:100,pvsg:100,epic:100", "--only_stage", "epic100", "--variant", "shuffled", "--steps", 300,
         "--eval_every", 100, "--batch", 16, "--device", "cpu"])
    ms = json.loads((models / "shuffled" / "stage_03_epic100" / "metrics.json").read_text())
    print("shuffled labels AP:", round(ms["tune_ap"]["boundary"]["macro"], 3))
    assert ms["tune_ap"]["boundary"]["macro"] < ap_b - 0.1, "shuffled labels should not learn"
    # cross-dataset: VidOR alone, judged on the PVSG tuning videos it never saw
    run([S8 / "train.py", "--labels", out / "labels.jsonl", "--features", feats, "--out", models, "--frozen", fz,
         "--stages", "vidor:100,pvsg:100,epic:100", "--only_stage", "epic100", "--variant", "only_vidor", "--steps", 200,
         "--eval_every", 100, "--batch", 16, "--device", "cpu"])
    mo = json.loads((models / "only_vidor" / "stage_03_epic100" / "metrics.json").read_text())
    assert mo["config"]["train_videos"] == {"vidor": 14}, mo["config"]["train_videos"]
    # a labels file that is not from the frozen manifest is refused
    other = tmp / "other_frozen.json"
    other.write_text(json.dumps({"sha256": "0" * 64}))
    r = subprocess.run([PY, S8 / "train.py", "--labels", out / "labels.jsonl", "--features", feats, "--out", tmp / "x",
                        "--frozen", other, "--device", "cpu"], capture_output=True, text=True)
    assert r.returncode != 0 and "frozen manifest" in (r.stderr + r.stdout), r.stderr[-500:]
    print("training ok (balanced stages, only_vidor transfer model, frozen check)")

    # evaluation and score files
    ev = run([S8 / "evaluate.py", "--labels", out / "labels.jsonl", "--features", feats, "--frozen", fz, "--model",
              f"final={models / 'stage_04_epic100' / 'model.pt'}", "--model",
              f"only_vidor={models / 'only_vidor' / 'stage_03_epic100' / 'model.pt'}", "--role", "tune", "--budgets", "8,16",
              "--out", out / "eval", "--device", "cpu"])
    rep = json.loads((out / "eval" / "eval.json").read_text())
    b = rep["ap"]["vidor"]["boundary"]
    print("tune vidor boundary AP: uniform", round(b["uniform"], 3), "change", round(b["change"], 3), "model", round(b["final"], 3))
    assert b["final"] > b["uniform"] and "M3_tiou0.5" in rep["photos"]["vidor"]["8"]["final"]
    assert "pvsg_clean" in rep["ap"], "clean subset reported"
    md = (out / "eval" / "eval.md").read_text()
    assert "Cross-dataset matrix" in md and "| only_vidor |" in md
    print([l for l in md.splitlines() if l.startswith("| only_vidor |") or l.startswith("| final |")][-2:])
    print(run([S8 / "export_scores.py", "--model", models / "stage_04_epic100" / "model.pt", "--features", feats,
               "--labels", out / "labels.jsonl", "--roles", "tune", "--out", out / "scores", "--device", "cpu"]).strip())
    sc_files = sorted((out / "scores").glob("*.json"))
    assert len(sc_files) == 6 and (out / "scores" / "0001_1014.json").is_file(), [p.name for p in sc_files]
    frames = load_agent_module("frames")
    scan = frames.load_score_scan(out / "scores", "0001_1014", 30.0)
    assert scan["method"] == "scores" and not scan["summary"]["missing"]
    sel, info = frames.plan_times_scores(scan, 0.0, 30.0, 8)
    assert len(sel) == 8 and sel[0] == 0.0 and sel[-1] == 30.0, sel
    print("evaluation + score files ok; overview photos for 0001/1014:", [round(t, 1) for t in sel])
    print("ALL S8 TESTS PASSED")


if __name__ == "__main__":
    main()
