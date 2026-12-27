#!/usr/bin/env python3
"""Write a copy of the PVSG dataset JSON with an extra split (default: dev80), so the normal
runner can use --split dev80. The copy is identical except for split[<source>][<name>].

    python -m tools.harness.make_split --gt_file "./datasets/PVSG dataset.json" \
        --out "./datasets/PVSG dev80.json"
Use the new file as --gt_file for running AND scoring.
"""
import argparse
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt_file", default="./datasets/PVSG dataset.json")
    ap.add_argument("--videos", default=str(Path(__file__).with_name("dev80_videos.json")))
    ap.add_argument("--out", default="./datasets/PVSG dev80.json")
    a = ap.parse_args()
    gt = json.loads(Path(a.gt_file).read_text(encoding="utf-8"))
    sel = json.loads(Path(a.videos).read_text(encoding="utf-8"))
    for src, ids in sel["videos"].items():
        known = set(gt["split"][src].get(sel["from_split"], []))
        missing = [i for i in ids if i not in known]
        if missing:
            raise SystemExit(f"{src}: {len(missing)} video(s) not in the {sel['from_split']} split: {missing[:3]}")
        gt["split"][src][sel["name"]] = ids
        print(f"{src}: {len(ids)} videos in split '{sel['name']}'")
    Path(a.out).write_text(json.dumps(gt), encoding="utf-8")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
