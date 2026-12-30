"""Test s8_frame_scorer/build_splits.py and s8_frame_scorer/dedup.py on mock annotation files (real formats), using the
real PVSG train/val and dev80 ids when they are available. No GPU, no downloads.

Run:  python s8_frame_scorer/tests/test_splits.py [PVSG_TRAIN_RUN_DIR PVSG_VAL_RUN_DIR DEV80_JSON]
The run dirs are any finished agent runs (folders <source>/<video_id>/) of the PVSG train / val
split; without them, synthetic PVSG ids are used.
"""
import csv
import json
import sys
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import build_splits as B  # noqa: E402
import dedup as D  # noqa: E402
import freeze as F  # noqa: E402
from common import check_frozen  # noqa: E402


def pvsg_ids(run_dir):
    out = {}
    for src in ("vidor", "epic_kitchen", "ego4d"):
        d = Path(run_dir) / src
        out[src] = sorted(p.name for p in d.iterdir() if p.is_dir()) if d.is_dir() else []
    return out


def main():
    tmp = Path(tempfile.mkdtemp())
    if len(sys.argv) == 4:
        train, val = pvsg_ids(sys.argv[1]), pvsg_ids(sys.argv[2])
        dev80 = Path(sys.argv[3])
    else:  # synthetic PVSG
        # Ego4D clips "<recording>_<n>": recording ego1 has a dev80 clip, a training clip and a val clip
        train = {"vidor": [f"{i:04d}_{1000 + i}" for i in range(60)],
                 "epic_kitchen": [f"P{i:02d}_1{i}" for i in range(1, 9)] + ["P02_50"],   # P02 is a dev80 person
                 "ego4d": ["ego0", "ego1_1", "ego1_2", "ego2_1", "ego2_2"] + [f"ego{i}" for i in range(3, 8)]}
        val = {"vidor": [f"{i:04d}_{2000 + i}" for i in range(10)], "epic_kitchen": ["P01_99", "P30_02"],
               "ego4d": ["egoV", "ego1_3"]}
        dev = {"vidor": train["vidor"][:10], "epic_kitchen": train["epic_kitchen"][:3], "ego4d": train["ego4d"][:2]}
        dev80 = tmp / "dev80.json"
        dev80.write_text(json.dumps({"name": "dev80", "from_split": "train", "videos": dev}))
    pvsg = tmp / "pvsg.json"
    pvsg.write_text(json.dumps({"split": {s: {"train": train[s], "val": val[s]} for s in train}}))
    dev = json.loads(dev80.read_text())["videos"]
    dev_ids = {v for ids in dev.values() for v in ids}

    # --- VidOR mock: some PVSG train videos in VidOR train, some PVSG val videos in VidOR val, one each way crossed
    pv_vidor_train = [v.replace("_", "/") for v in train["vidor"]]
    pv_vidor_val = [v.replace("_", "/") for v in val["vidor"]]
    vidor = tmp / "vidor"
    tr_ids = [f"{1500 + i // 50:04d}/{9000000 + i}" for i in range(500)] + pv_vidor_train[: len(pv_vidor_train) // 2] + pv_vidor_val[:3]
    va_ids = [f"{1600 + i // 50:04d}/{8000000 + i}" for i in range(120)] + pv_vidor_val[3:] + pv_vidor_train[len(pv_vidor_train) // 2:][:5]
    for split, ids in (("training", tr_ids), ("validation", va_ids)):
        for v in ids:
            f = vidor / split / f"{v}.json"
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text("{}")
    # --- VidVRD mock
    vrd = tmp / "vidvrd"
    for split, n, off in (("train", 800, 0), ("test", 200, 5000)):
        (vrd / split).mkdir(parents=True, exist_ok=True)
        for i in range(n):
            (vrd / split / f"ILSVRC2015_train_{off + i:08d}.json").write_text("{}")
    # --- EPIC mock (PVSG's EPIC videos are inside EPIC train)
    epic = tmp / "epic"
    epic.mkdir()
    all_pvsg_epic = train["epic_kitchen"] + val["epic_kitchen"]
    people = sorted({v.split("_")[0] for v in all_pvsg_epic} | {f"P{i:02d}" for i in range(1, 38)})
    ep_train = all_pvsg_epic + [f"{p}_{100 + k}" for p in people for k in range(3)]
    ep_val = [f"{p}_{200 + k}" for p in people[:10] for k in range(2)]
    for name, vids in (("EPIC_100_train.csv", ep_train), ("EPIC_100_validation.csv", ep_val)):
        with open(epic / name, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["narration_id", "participant_id", "video_id", "start_timestamp", "stop_timestamp", "verb", "noun"])
            for v in vids:
                for k in range(2):  # several segments per video
                    w.writerow([f"{v}_{k}", v.split("_")[0], v, "00:00:01.00", "00:00:03.00", "take", "cup"])
    # --- SVG2 mock
    svg = tmp / "svg2_index.csv"
    with open(svg, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["video_id", "source", "sav_id"])
        for i in range(300):
            w.writerow([f"sav_{i:06d}", "sa-v", f"sav_{i:06d}"])
        for i in range(300):
            w.writerow([f"pvd_{i:06d}", "pvd", ""])
        for i in range(300, 340):   # two clips of one SA-V source video each
            for c in (1, 2):
                w.writerow([f"clip_{i}_{c}", "sa-v", f"sav_{i:06d}"])
        w.writerow(["clip_from_test_source", "sa-v", "sav_000500"])
    s2t = tmp / "svg2test.csv"
    with open(s2t, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["video_id", "sav_id"])
        for i in range(10):
            w.writerow([f"t{i}", f"sav_{i:06d}"])   # 10 SVG2test videos come from SA-V
        for i in range(5):
            w.writerow([f"vspw{i}", ""])
        w.writerow(["sav_000500_test", ""])   # no sav_id column value: the source id is read from the name

    out = tmp / "out"
    m = B.main(["--pvsg_json", str(pvsg), "--dev80", str(dev80), "--vidor_ann", str(vidor), "--vidvrd_ann", str(vrd),
                "--epic_dir", str(epic), "--svg2_index", str(svg), "--svg2test", str(s2t), "--out", str(out),
                "--vidor_tune", "50", "--vidor_agent_tune", "40", "--vidor_agent_test", "20", "--vidvrd_tune", "100",
                "--vidvrd_agent_tune", "40", "--svg2_sav", "100", "--svg2_pvd", "100", "--svg2_tune", "20"])
    rows = list(csv.DictReader(open(out / "manifest.csv")))
    keys = [(r["dataset"], r["video_id"]) for r in rows]
    assert len(keys) == len(set(keys)), "a video has two roles"
    R = {(r["dataset"], r["video_id"]): r for r in rows}

    # R1 PVSG
    for v in dev_ids:
        assert R[("pvsg", v)]["role"] == "tune" and R[("pvsg", v)]["agent_tune"] == "1"
    for s in val:
        for v in val[s]:
            assert R[("pvsg", v)]["role"] == "test"
    n_train = sum(len(x) for x in train.values())
    rep = json.loads((out / "report.json").read_text())
    g = rep["pvsg_groups"]
    n_rm = len(g["train_removed_same_recording"]) + len(g["train_removed_same_person"])
    assert sum(1 for r in rows if r["dataset"] == "pvsg" and r["role"] == "s8_train") == n_train - len(dev_ids) - n_rm
    # R1b source recordings: no training clip shares a recording (Ego4D) or a person (EPIC) with dev80 / val;
    # dev80 / val clips that share a recording with each other are kept but not clean
    rec = lambda v: B.ego4d_recording(v, {})  # noqa: E731
    pv_rows = {v: r for (ds, v), r in R.items() if ds == "pvsg"}
    held = {r["recording"] for r in pv_rows.values() if r["role"] in ("tune", "test")}
    blocked_pp = {v.split("_")[0] for v in dev.get("epic_kitchen", [])} | {v.split("_")[0] for v in val["epic_kitchen"]}
    for v, r in pv_rows.items():
        if r["role"] == "s8_train":
            assert r["recording"] not in held, v
            assert not (r["source"] == "epic_kitchen" and v.split("_")[0] in blocked_pp), v
        assert r["recording"] == (rec(v) if r["source"] == "ego4d" else v)
    tune_rec = {r["recording"] for r in pv_rows.values() if r["role"] == "tune"}
    test_rec = {r["recording"] for r in pv_rows.values() if r["role"] == "test"}
    for v, r in pv_rows.items():
        if r["role"] in ("tune", "test"):
            assert (r["clean"] == "0") == (r["recording"] in tune_rec and r["recording"] in test_rec), (v, r)
    lists = json.loads((out / "lists.json").read_text())
    print("R1b ok: Ego4D recordings in two roles:", len(g["ego4d_recordings_in_two_roles"]),
          "| training clips removed (same recording):", len(g["train_removed_same_recording"]),
          "| (same EPIC person):", len(g["train_removed_same_person"]),
          "| dev80 not clean:", len(g["tune_not_clean"]), "| val not clean:", len(g["test_not_clean"]),
          "| clean val:", len(lists.get("pvsg.test_clean", [])), "of", len(lists.get("pvsg.test", [])))
    # R2 every PVSG video found in VidOR is removed, in train and in val
    pv_all = set(pv_vidor_train + pv_vidor_val)
    for (ds, v), r in R.items():
        if ds == "vidor" and v in pv_all:
            assert r["role"] == "removed", (v, r)
        if ds == "vidor" and r["role"] in ("s8_train", "tune", "test"):
            assert v not in pv_all
    assert all(R[("pvsg", v.replace("/", "_"))]["found_in"] for v in pv_all if ("vidor", v) in R)
    # R3 sizes and fixed subsets
    c = Counter((r["dataset"], r["role"]) for r in rows)
    assert c[("vidor", "tune")] == 50 and sum(1 for r in rows if r["dataset"] == "vidor" and r["agent_tune"] == "1") == 40
    assert sum(1 for r in rows if r["dataset"] == "vidor" and r["agent_test"] == "1") == 20
    # R4 VidVRD
    assert c[("vidvrd", "tune")] == 100 and c[("vidvrd", "s8_train")] == 700 and c[("vidvrd", "test")] == 200
    # R5 EPIC: PVSG videos and every video of dev80 / PVSG-val people removed
    blocked = {v.split("_")[0] for v in dev.get("epic_kitchen", [])} | {v.split("_")[0] for v in val["epic_kitchen"]}
    for (ds, v), r in R.items():
        if ds == "epic":
            if v in all_pvsg_epic or v.split("_")[0] in blocked:
                assert r["role"] == "removed", (v, r)
            elif r["role"] == "s8_train":
                assert v.split("_")[0] not in blocked
    assert set(rep["epic_blocked_people"]) == blocked
    # R6 SVG2test's SA-V videos never in the SVG2 pool
    for i in range(10):
        assert R[("svg2", f"sav_{i:06d}")]["role"] == "removed"
    assert R[("svg2", "clip_from_test_source")]["role"] == "removed", "source id read from the SVG2test name"
    assert c[("svg2test", "test")] == 16 and 20 <= c[("svg2", "tune")] <= 21 and 200 <= c[("svg2", "tune")] + c[("svg2", "s8_train")] <= 202
    by_src = {}
    for (ds, v), r in R.items():
        if ds == "svg2" and r["role"] in ("tune", "s8_train", "not_used"):
            by_src.setdefault(r["recording"], set()).add(r["role"])
    assert all(len(x) == 1 for x in by_src.values()), "clips of one source video got different roles"
    # stable seeds: removing an unchosen id does not change the chosen subset
    ids = [f"v{i}" for i in range(100)]
    first = B.seeded(ids, 0, "t")[:10]
    rest = [x for x in ids if x != B.seeded(ids, 0, "t")[50]]
    assert B.seeded(rest, 0, "t")[:10] == first
    print("build_splits ok;", "EPIC blocked people:", len(blocked), sorted(blocked))

    # --- dedup with fake embeddings: one VidOR train video is a copy of a PVSG val video,
    # one VidOR train video is a copy of a VidOR tuning video; test-vs-test is never compared
    rng = np.random.default_rng(0)
    base = {}

    def fake_embed_factory(copies):
        def embed(path):
            key = Path(path).stem
            src = copies.get(key, key)
            if src not in base:
                base[src] = rng.normal(size=(3, 16))
            f = base[src] + (rng.normal(scale=0.01, size=(3, 16)) if src != key else 0)
            return f / np.linalg.norm(f, axis=1, keepdims=True)
        return embed

    vid_train = sorted(v for (ds, v), r in R.items() if ds == "vidor" and r["role"] == "s8_train")
    vid_tune = sorted(v for (ds, v), r in R.items() if ds == "vidor" and r["role"] == "tune")
    pv_val0 = val["vidor"][0]
    copies = {vid_train[0].split("/")[1]: pv_val0, vid_train[1].split("/")[1]: vid_tune[0].split("/")[1]}
    vroot = tmp / "videos"
    for r in rows:  # create empty placeholder files so paths resolve
        if r["role"] in ("s8_train", "tune", "test") and r["dataset"] in ("vidor", "pvsg"):
            p = D.video_path(r, {"vidor": str(vroot / "vidor"), "pvsg": str(vroot / "pvsg")}, D.PATTERNS)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"")
    rows2, dups = D.main(["--manifest", str(out / "manifest.csv"), "--root", f"vidor={vroot / 'vidor'}",
                          "--root", f"pvsg={vroot / 'pvsg'}"], embed=fake_embed_factory(copies))
    removed = {(r["dataset"], r["video_id"]) for r in rows2 if r["reason"].startswith("near-duplicate")}
    assert ("vidor", vid_train[0]) in removed and ("vidor", vid_train[1]) in removed, removed
    assert len(removed) == 2, removed
    assert all(r["role"] == "test" for r in rows2 if (r["dataset"], r["video_id"]) == ("pvsg", pv_val0))
    print("dedup ok; removed:", sorted(removed))

    # --- freeze: after this the split cannot change silently
    F.main(["--splits", str(out)])
    fz = json.loads((out / "frozen.json").read_text())
    assert fz["sha256"] and fz["counts"]["pvsg.tune"] == len(dev_ids) and "pvsg.test_clean" in fz["subsets"]
    try:
        B.main(["--pvsg_json", str(pvsg), "--dev80", str(dev80), "--out", str(out)])
        raise AssertionError("build_splits overwrote a frozen split")
    except SystemExit as e:
        assert "FROZEN" in str(e)
    check_frozen(out / "frozen.json", manifest_path=out / "manifest_final.csv")
    bad = tmp / "changed.csv"
    bad.write_text((out / "manifest_final.csv").read_text().replace("s8_train", "tune", 1))
    try:
        check_frozen(out / "frozen.json", manifest_path=bad)
        raise AssertionError("a changed manifest passed the frozen check")
    except SystemExit as e:
        assert "not the frozen manifest" in str(e)
    print("freeze ok: sha256", fz["sha256"][:12])
    print("ALL S8 SPLIT TESTS PASSED")


if __name__ == "__main__":
    main()
