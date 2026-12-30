#!/usr/bin/env python3
"""Turn VidOR or ImageNet-VidVRD annotations into the PVSG file layout, so the agent
(evaluate_pvsg_benchmark.py) and the scorers (score_parallel.py, report_metrics.py) run on them
unchanged. No model calls.

Which videos: the tuning and test videos of the S8 split manifest (s8_frame_scorer/splits;
use manifest_final.csv, i.e. after the near-duplicate check). Split names written:
  vidor : tune (all 300 held-out train videos), tune40 (the fixed 40 for agent runs),
          test (VidOR val minus PVSG), test200 (the fixed random 200 for the final agent test)
  vidvrd: tune (100 held-out train videos), tune40, test (the 200 test videos)
Training videos of the frame scorer are NOT written (the agent never runs on them).

Times: VidOR/VidVRD end_fid is EXCLUSIVE; PVSG ends are inclusive and the scorers read a span
as (start / fps, (end + 1) / fps). So [begin_fid, end_fid) is written as [begin_fid, end_fid - 1]
with meta fps = the video's own fps: the scored seconds are exactly begin/fps .. end/fps.

Output:
  <out_root>/<dataset>/videos/<video id>.mp4   (symlinks to the real files; VidOR "0001/2401075277"
                                                 becomes "0001_2401075277", as in PVSG)
  <out_root>/<dataset>_gt.json                 {"objects": {"thing": [...], "stuff": []},
                                                 "relations": [...], "split": {...}, "data": [...]}

Example (VidOR):
  python -m tools.harness.convert_to_pvsg_format --dataset vidor \\
      --ann_root /data/vidor/annotation --video_root /data/vidor/video \\
      --manifest s8_out/splits/manifest_final.csv --out_root ./datasets_v5
  python evaluate_pvsg_benchmark.py --dataset_root ./datasets_v5 --gt_file ./datasets_v5/vidor_gt.json \\
      --datasets vidor --split tune40 --base_v5 ...
"""
import argparse
import csv
import json
import os
import sys
from collections import defaultdict
from pathlib import Path


def safe_id(video_id: str) -> str:
    return str(video_id).replace("/", "_")


def norm_pred(p) -> str:
    return " ".join(str(p).replace("_", " ").replace("-", " ").split()).lower()


def ann_path(dataset, ann_root: Path, video_id: str, role: str):
    if dataset == "vidor":
        sub = "training" if role == "tune" else "validation"
        p = ann_root / sub / f"{video_id}.json"
        if not p.is_file():  # try the other folder
            p = ann_root / ("validation" if sub == "training" else "training") / f"{video_id}.json"
        return p
    sub = "train" if role == "tune" else "test"
    p = ann_root / sub / f"{video_id}.json"
    return p if p.is_file() else ann_root / ("test" if sub == "train" else "train") / f"{video_id}.json"


def video_path(dataset, video_root: Path, video_id: str, ann: dict):
    if dataset == "vidor":
        rel = ann.get("video_path") or f"{video_id}.mp4"
        return video_root / rel
    return video_root / f"{video_id}.mp4"


def convert_record(ann: dict, vid: str):
    fps = float(ann.get("fps") or 30.0)
    n = int(ann.get("frame_count") or 0)
    objects = [{"object_id": int(o["tid"]), "category": str(o["category"]).replace("_", " ").lower(), "is_thing": True}
               for o in ann.get("subject/objects", [])]
    spans = defaultdict(list)
    for r in ann.get("relation_instances", []):
        b, e = int(r["begin_fid"]), int(r["end_fid"])
        if e <= b:
            continue
        spans[(int(r["subject_tid"]), int(r["object_tid"]), norm_pred(r["predicate"]))].append([b, e - 1])
    relations = [[s, o, p, sorted(v)] for (s, o, p), v in sorted(spans.items())]
    meta = {"fps": fps, "num_frames": n, "width": ann.get("width"), "height": ann.get("height"),
            "duration": round(n / fps, 2) if fps else None}
    return {"video_id": safe_id(vid), "meta": meta, "objects": objects, "relations": relations}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=["vidor", "vidvrd"])
    ap.add_argument("--ann_root", required=True, help="vidor: folder with training/ and validation/; vidvrd: folder with train/ and test/")
    ap.add_argument("--video_root", required=True, help="vidor: the video/ folder (FFFF/VVVV.mp4); vidvrd: folder with <id>.mp4")
    ap.add_argument("--manifest", required=True, help="manifest_final.csv from the S8 split step")
    ap.add_argument("--out_root", required=True)
    ap.add_argument("--copy", action="store_true", help="copy the videos instead of symlinking")
    ap.add_argument("--frozen", default=None, help="frozen.json of the S8 split: refuse a manifest that is not the frozen one")
    args = ap.parse_args()
    if args.frozen:
        import hashlib
        sha = hashlib.sha256(Path(args.manifest).read_bytes()).hexdigest()
        if sha != json.loads(Path(args.frozen).read_text())["sha256"]:
            sys.exit(f"{args.manifest} is not the frozen manifest: the tuning/test subsets would differ")

    ds = args.dataset
    ann_root, video_root, out_root = Path(args.ann_root), Path(args.video_root), Path(args.out_root)
    rows = [r for r in csv.DictReader(open(args.manifest)) if r["dataset"] == ds and r["role"] in ("tune", "test")]
    if not rows:
        sys.exit(f"no tune/test rows for {ds} in {args.manifest}")
    vdir = out_root / ds / "videos"
    vdir.mkdir(parents=True, exist_ok=True)

    split = defaultdict(list)
    data, objs, preds, missing = [], set(), set(), []
    for r in sorted(rows, key=lambda x: x["video_id"]):
        vid, role = r["video_id"], r["role"]
        ap_ = ann_path(ds, ann_root, vid, role)
        if not ap_.is_file():
            missing.append(f"{vid}: no annotation {ap_}")
            continue
        ann = json.loads(ap_.read_text())
        src = video_path(ds, video_root, vid, ann)
        if not src.is_file():
            missing.append(f"{vid}: no video {src}")
            continue
        dst = vdir / f"{safe_id(vid)}.mp4"
        if not dst.exists():
            if args.copy:
                import shutil
                shutil.copy2(src, dst)
            else:
                os.symlink(src.resolve(), dst)
        rec = convert_record(ann, vid)
        data.append(rec)
        objs.update(o["category"] for o in rec["objects"])
        preds.update(x[2] for x in rec["relations"])
        split[role].append(rec["video_id"])
        if r.get("agent_tune") == "1":
            split["tune40"].append(rec["video_id"])
        if r.get("agent_test") == "1":
            split["test200" if ds == "vidor" else "test"].append(rec["video_id"])
    if ds == "vidvrd":
        split["test"] = sorted(set(split["test"]))
    gt = {"objects": {"thing": sorted(objs), "stuff": []}, "relations": sorted(preds),
          "split": {ds: {k: sorted(v) for k, v in split.items()}}, "data": data,
          "source": f"{ds} converted by tools/harness/convert_to_pvsg_format.py (end_fid exclusive -> inclusive)"}
    gt_path = out_root / f"{ds}_gt.json"
    gt_path.write_text(json.dumps(gt), encoding="utf-8")
    print(f"wrote {gt_path}: {len(data)} videos, {len(objs)} object words, {len(preds)} relation words")
    print("splits:", {k: len(v) for k, v in gt["split"][ds].items()})
    if missing:
        (out_root / f"{ds}_missing.txt").write_text("\n".join(missing) + "\n")
        print(f"{len(missing)} videos skipped (see {out_root / f'{ds}_missing.txt'})")


if __name__ == "__main__":
    main()
