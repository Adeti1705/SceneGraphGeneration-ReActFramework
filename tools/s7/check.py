"""Validate all maps and measure full-video eight-frame overview coverage offline."""
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from decord import VideoReader

from tools.harness.common import load_gt, SHORT_SECONDS
from .prepare import videos, ROOT
from videoseek.harness.dino import load_map, sample
from videoseek.harness.relation_kinds import is_spatial


def check(root):
    _, gt = load_gt(Path(root) / "PVSG dev80.json")
    counts = Counter()
    for _, vid, path in videos(root):
        vr = VideoReader(str(path), num_threads=1)
        fps = float(vr.get_avg_fps())
        scan = load_map(ROOT / "maps", vid, vr)
        end = (len(vr) - 1) / fps
        plans = {"uniform8": np.linspace(0, len(vr)-1, 8, dtype=int),
                 "dino8": sample(scan, fps, len(vr), 0, end, "overview")}
        for _, pred, _, spans in gt[vid]["relations"]:
            if not spans:
                continue
            groups = ["all", "spatial" if is_spatial(pred) else "action"]
            if sum(b-a for a,b in spans) < SHORT_SECONDS:
                groups.append("short")
            for group in groups:
                counts[group] += 1
                for method, idx in plans.items():
                    counts[group, method] += any(a <= t < b for t in idx / fps for a,b in spans)
    print("80 maps verified. Overview coverage (one or more hits, pooled over relations)")
    for group in ("all", "action", "spatial", "short"):
        print(group, *(f"{m}={counts[group,m]}/{counts[group]}" for m in ("uniform8","dino8")))


if __name__ == "__main__":
    check(sys.argv[1])
