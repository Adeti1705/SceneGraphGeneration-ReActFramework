#!/usr/bin/env python3
"""Step 2b: FREEZE the split before any tuning. No model calls.

Writes <splits>/frozen.json next to manifest_final.csv:
  - the sha256 of manifest_final.csv (every role, every fixed agent subset);
  - the split seed (report.json) and the training seed;
  - counts per dataset and role, and the fixed agent subsets (dev80, VidOR / VidVRD tune40,
    VidOR test200, VidVRD test, PVSG val, SVG2test), clean subsets included;
  - the git commit of the code.
After this:
  - build_splits.py and dedup.py refuse to write into this folder;
  - labels.py refuses a manifest whose sha256 differs;
  - train.py, evaluate.py and export_scores.py refuse labels made from another manifest.
So every tuning choice and the final test use exactly the same, pre-registered videos.

Example:  python s8_frame_scorer/freeze.py --splits s8_out/splits
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import REPO, read_manifest, sha256_file  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--splits", required=True, help="folder with manifest_final.csv (after dedup.py)")
    ap.add_argument("--train_seed", type=int, default=0)
    ap.add_argument("--force", action="store_true", help="replace an existing frozen.json (only before any tuning!)")
    a = ap.parse_args(argv)
    d = Path(a.splits)
    man = d / "manifest_final.csv"
    if not man.is_file():
        raise SystemExit(f"{man} missing: run build_splits.py and dedup.py first")
    fz = d / "frozen.json"
    sha = sha256_file(man)
    if fz.is_file() and not a.force:
        old = json.loads(fz.read_text())
        if old.get("sha256") == sha:
            print(f"already frozen: {fz} (sha256 {sha[:12]})")
            return
        raise SystemExit(f"{fz} exists with another manifest: the split changed after freezing. Not overwritten.")
    rows = read_manifest(man)
    rep = json.loads((d / "report.json").read_text()) if (d / "report.json").is_file() else {}
    counts = Counter(f"{r['dataset']}.{r['role']}" for r in rows)
    subsets = {}
    for r in rows:
        if r["role"] not in ("tune", "test"):
            continue
        k = f"{r['dataset']}.{r['role']}"
        subsets.setdefault(k, []).append(r["video_id"])
        if str(r.get("clean", "1")) != "0":
            subsets.setdefault(k + "_clean", []).append(r["video_id"])
        if r.get("agent_tune") == "1":
            subsets.setdefault(f"{r['dataset']}.agent_tune", []).append(r["video_id"])
        if r.get("agent_test") == "1":
            subsets.setdefault(f"{r['dataset']}.agent_test", []).append(r["video_id"])
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip()
    except Exception:
        commit = None
    info = {"frozen_at": time.strftime("%Y-%m-%d %H:%M:%S"), "manifest": man.name, "sha256": sha,
            "split_seed": rep.get("seed"), "train_seed": a.train_seed, "git_commit": commit,
            "counts": dict(sorted(counts.items())), "subsets": {k: sorted(v) for k, v in sorted(subsets.items())}}
    fz.write_text(json.dumps(info, indent=1))
    print(f"FROZEN: {fz}  sha256 {sha[:12]}")
    for k, n in sorted(counts.items()):
        print(f"  {k}: {n}")


if __name__ == "__main__":
    main()
