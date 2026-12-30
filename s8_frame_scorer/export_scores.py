#!/usr/bin/env python3
"""Step 7: write the per-second score files the agent reads (--frame_select scores).

One file per video, <out>/<video id>.json (VidOR "FFFF/VVVV" becomes "FFFF_VVVV", the file
name the agent uses), for the tuning and test videos (the agent never runs on training videos):
  {"video_id", "fps": 1, "t0": 0.5, "boundary": [...], "short": [...], "active": [...],
   "source": "s8 <stage> <model path>"}
Value i is about time t0 + i seconds. Then give Aditi the folder:
  S8_SCORES=<out> bash scripts/run_harness_v5.sh coverage5 v5_s8

It only needs features (not labels), so it can also score videos outside the manifest:
  --videos DATASET:ID,DATASET:ID   or   --all_features (every .npz under --features)

Example:
  python s8_frame_scorer/export_scores.py --model s8_out/models/stage_08_vidvrd100/model.pt \\
      --features s8_out/features --labels s8_out/labels.jsonl --roles tune,test --out s8_out/scores/stage08
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import safe_id, write_json  # noqa: E402
from labels import load_labels  # noqa: E402
from scorer import HEADS, Item, load_features, load_model, predict  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--features", required=True)
    ap.add_argument("--labels", default=None, help="labels.jsonl: which videos have the roles below")
    ap.add_argument("--roles", default="tune,test")
    ap.add_argument("--videos", default=None, help="DATASET:ID,DATASET:ID instead of --labels/--roles")
    ap.add_argument("--all_features", action="store_true", help="every feature file under --features")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default=None)
    ap.add_argument("--frozen", default=None, help="frozen.json: refuse labels not made from the frozen manifest")
    a = ap.parse_args(argv)
    if a.labels and a.frozen:
        from common import check_frozen
        check_frozen(a.frozen, labels_path=a.labels)

    import torch
    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg = load_model(a.model, device)
    feat = Path(a.features)
    if a.videos:
        wanted = [tuple(x.split(":", 1)) for x in a.videos.split(",")]
        paths = [(ds, vid, feat / ds / f"{safe_id(vid)}.npz") for ds, vid in wanted]
    elif a.all_features:
        paths = [(p.parent.name, p.stem, p) for p in sorted(feat.glob("*/*.npz")) if not p.name.endswith(".tmp.npz")]
    else:
        if not a.labels:
            sys.exit("give --labels (with --roles), --videos or --all_features")
        roles = set(a.roles.split(","))
        paths = [(ds, vid, feat / ds / f"{safe_id(vid)}.npz") for (ds, vid), lab in sorted(load_labels(a.labels).items())
                 if lab["role"] in roles]
    out = Path(a.out)
    n = missing = 0
    src = f"s8 {cfg.get('stage')} {cfg.get('variant', 'full')} {a.model}"
    for ds, vid, p in paths:
        if not p.is_file():
            missing += 1
            continue
        x = load_features(p, cfg["groups"], cfg.get("position_only", False))
        it = Item(dataset=ds, video_id=vid, x=x.astype(np.float16))
        sc = predict(model, [it], device)[0]
        rec = {"video_id": safe_id(vid), "dataset": ds, "fps": 1, "t0": 0.5, "source": src}
        for k, h in enumerate(HEADS):
            rec[h] = [round(float(v), 3) for v in sc[:, k]]
        write_json(out / f"{safe_id(vid)}.json", rec)
        n += 1
    print(f"wrote {n} score files to {out}" + (f"; {missing} videos have no features yet" if missing else ""))


if __name__ == "__main__":
    main()
