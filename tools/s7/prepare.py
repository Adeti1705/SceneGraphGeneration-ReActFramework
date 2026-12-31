"""Stage only resized RGB samples from the local dev80 split. No network."""
import json
import sys
from pathlib import Path

import numpy as np
from decord import VideoReader

from tools.harness.common import find_videos

ROOT = Path(".s7")
STAGE = ROOT / "input"


def videos(root):
    gt = json.loads((Path(root) / "PVSG dev80.json").read_text())
    want = json.loads(Path("tools/harness/dev80_videos.json").read_text())["videos"]
    found = find_videos(root, gt, want, "dev80")
    if len(found) != 80 or {(d, v) for d, v, _ in found} != {(d, v) for d in want for v in want[d]}:
        raise ValueError("Expected the exact 80 local videos from tools/harness/dev80_videos.json")
    return found


def prepare(root):
    STAGE.mkdir(parents=True, exist_ok=True)
    for i, (_, vid, path) in enumerate(videos(root), 1):
        out = STAGE / f"{vid}.npz"
        if out.exists() and out.stat().st_mtime_ns >= path.stat().st_mtime_ns:
            continue
        vr = VideoReader(str(path), width=224, height=224, num_threads=2)
        fps = float(vr.get_avg_fps())
        if abs(fps - round(fps)) > 0.01:
            raise ValueError(f"Expected integral dev80 FPS, got {fps} for {vid}")
        idx = np.arange(0, len(vr), max(1, round(fps)))
        # Decode in presentation order without retaining full resolution frames.
        rgb = np.empty((len(idx), 224, 224, 3), dtype=np.uint8)
        for j, frame in enumerate(vr):
            if j % round(fps) == 0:
                rgb[j // round(fps)] = frame.asnumpy()
        if j + 1 != len(vr):
            raise ValueError(f"Incomplete decode: {vid}")
        tmp = ROOT / "staging.npz"
        np.savez_compressed(tmp, rgb=rgb, times=idx / fps, frames=len(vr))
        tmp.replace(out)
        print(f"{i}/80 {vid} {len(idx)} samples", flush=True)


if __name__ == "__main__":
    prepare(sys.argv[1])
