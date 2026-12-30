#!/usr/bin/env python3
"""Near-duplicate check across ALL datasets and roles (catches overlaps that names don't show).

For every video in manifest.csv (roles s8_train, tune, test) it takes 3 photos (at 25%, 50% and
75% of the video), computes CLIP image features, and compares videos of DIFFERENT roles:
  s8_train vs tune, s8_train vs test, tune vs test.
Two videos are near-duplicates when their average features have cosine >= --threshold AND their
photos match one by one (mean best-match cosine >= --frame_threshold). Then:
  - a test video is never removed; its training / tuning copy is removed (a dev80 video is kept
    and marked clean=0 instead: dev80 is fixed);
  - between training and tuning, the training copy is removed.
Writes manifest_final.csv (the manifest with these removals) and duplicates.csv (for review).

Video paths: --root DATASET=DIR, and the default file patterns below (change with --pattern):
  pvsg   {root}/{source}/videos/{video_id}.mp4     (as in Aditi's datasets folder)
  vidor  {root}/{video_id}.mp4                     (video_id = "0000/2401075277")
  vidvrd {root}/{video_id}.mp4
  epic   {root}/{participant}/videos/{video_id}.MP4
  svg2, svg2test  {root}/{video_id}.mp4
Missing files are listed in missing_videos.txt and skipped (re-run when they are there).

Example (one free GPU):
  CUDA_VISIBLE_DEVICES=1 python s8_frame_scorer/dedup.py --manifest s8_out/splits/manifest.csv \
      --root pvsg=datasets --root vidor=data/vidor/video --root vidvrd=data/vidvrd/videos \
      --root epic=data/EPIC-KITCHENS --root svg2=data/svg2/videos --root svg2test=data/svg2test/videos \
      --cache s8_out/dedup_cache
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

PATTERNS = {
    "pvsg": "{root}/{source}/videos/{video_id}.mp4",
    "vidor": "{root}/{video_id}.mp4",
    "vidvrd": "{root}/{video_id}.mp4",
    "epic": "{root}/{participant}/videos/{video_id}.MP4",
    "svg2": "{root}/{video_id}.mp4",
    "svg2test": "{root}/{video_id}.mp4",
}
PAIRS = (("s8_train", "tune"), ("s8_train", "test"), ("tune", "test"))


def read_manifest(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def write_manifest(rows, path):
    cols = list(rows[0].keys()) if rows else []
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


class ClipEmbedder:
    """3 photos per video -> L2-normalised CLIP features (frames x dim)."""

    def __init__(self, model="ViT-B-16", pretrained="openai", device=None):
        import torch
        import open_clip
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model, _, self.prep = open_clip.create_model_and_transforms(model, pretrained=pretrained, device=self.device)
        self.model.eval()

    def __call__(self, path, n=3):
        from PIL import Image
        imgs = [self.prep(Image.fromarray(f)) for f in read_photos(path, np.linspace(0.25, 0.75, n))]
        with self.torch.no_grad():
            x = self.model.encode_image(self.torch.stack(imgs).to(self.device)).float()
        x = x / x.norm(dim=-1, keepdim=True)
        return x.cpu().numpy()


def read_photos(path, where):
    """RGB photos at the given fractions of the video (OpenCV only, no decord needed)."""
    import cv2
    cap = cv2.VideoCapture(str(path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if not cap.isOpened() or n <= 0:
        raise IOError(f"cannot read {path}")
    out = []
    for q in where:
        cap.set(cv2.CAP_PROP_POS_FRAMES, min(n - 1, int(n * float(q))))
        ok, fr = cap.read()
        if not ok:  # some files report too many frames: step back to the last readable one
            cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, n - 5))
            ok, fr = cap.read()
        if not ok:
            raise IOError(f"cannot read a photo of {path}")
        out.append(np.ascontiguousarray(fr[:, :, ::-1]))
    cap.release()
    return out


def video_path(row, roots, patterns):
    ds = row["dataset"]
    if ds not in roots:
        return None
    return Path(patterns[ds].format(root=roots[ds], **row))


def embed_all(rows, roots, patterns, embed, cache_dir):
    feats, missing = {}, []
    cache_dir = Path(cache_dir) if cache_dir else None
    if cache_dir:
        cache_dir.mkdir(parents=True, exist_ok=True)
    for r in rows:
        if r["role"] not in ("s8_train", "tune", "test"):
            continue
        key = (r["dataset"], r["video_id"])
        cf = cache_dir / f"{r['dataset']}__{r['video_id'].replace('/', '_')}.npy" if cache_dir else None
        if cf is not None and cf.is_file():
            feats[key] = np.load(cf)
            continue
        p = video_path(r, roots, patterns)
        if p is None or not p.is_file():
            missing.append(f"{r['dataset']}\t{r['video_id']}\t{p}")
            continue
        try:
            f = embed(p)
        except Exception as exc:  # unreadable video: report, do not guess
            missing.append(f"{r['dataset']}\t{r['video_id']}\t{p}\t{type(exc).__name__}: {exc}")
            continue
        feats[key] = f
        if cf is not None:
            np.save(cf, f)
    return feats, missing


def find_duplicates(rows, feats, threshold=0.95, frame_threshold=0.93, chunk=4096):
    by_role = {}
    for r in rows:
        key = (r["dataset"], r["video_id"])
        if key in feats and r["role"] in ("s8_train", "tune", "test"):
            by_role.setdefault(r["role"], []).append(key)
    dups = []
    for ra, rb in PAIRS:
        A, B = by_role.get(ra, []), by_role.get(rb, [])
        if not A or not B:
            continue
        mean = lambda keys: np.stack([feats[k].mean(0) / np.linalg.norm(feats[k].mean(0)) for k in keys])  # noqa: E731
        MB = mean(B)
        for s in range(0, len(A), chunk):
            MA = mean(A[s:s + chunk])
            sim = MA @ MB.T
            for i, j in zip(*np.where(sim >= threshold)):
                ka, kb = A[s + i], B[j]
                fm = float((feats[ka] @ feats[kb].T).max(1).mean())  # photos match one by one
                if fm >= frame_threshold:
                    dups.append({"remove_dataset": ka[0], "remove_video": ka[1], "remove_role": ra,
                                 "keep_dataset": kb[0], "keep_video": kb[1], "keep_role": rb,
                                 "video_cos": round(float(sim[i, j]), 4), "frame_cos": round(fm, 4)})
    return dups


def apply(rows, dups):
    idx = {(r["dataset"], r["video_id"]): r for r in rows}
    for d in dups:
        r = idx[(d["remove_dataset"], d["remove_video"])]
        if r["dataset"] == "pvsg" and r["role"] == "tune":
            # dev80 is fixed (earlier agent runs used it): keep it, mark it not clean
            r["clean"] = "0"
            r["reason"] = (r.get("reason") or "") + f"; near-duplicate of {d['keep_dataset']} {d['keep_video']} ({d['keep_role']})"
        elif r["role"] in ("s8_train", "tune"):
            r["role"] = "removed"
            r["reason"] = f"near-duplicate of {d['keep_dataset']} {d['keep_video']} ({d['keep_role']})"
            r["agent_tune"] = "0"
    return rows


def main(argv=None, embed=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--root", action="append", default=[], help="DATASET=DIR (repeat)")
    ap.add_argument("--pattern", action="append", default=[], help="DATASET=PATTERN (repeat), see the defaults above")
    ap.add_argument("--threshold", type=float, default=0.95)
    ap.add_argument("--frame_threshold", type=float, default=0.93)
    ap.add_argument("--cache", default=None)
    ap.add_argument("--out", default=None, help="folder for outputs (default: the manifest's folder)")
    a = ap.parse_args(argv)
    roots = dict(x.split("=", 1) for x in a.root)
    patterns = dict(PATTERNS)
    patterns.update(dict(x.split("=", 1) for x in a.pattern))
    rows = read_manifest(a.manifest)
    out = Path(a.out or Path(a.manifest).parent)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "frozen.json").is_file():
        raise SystemExit(f"{out} is FROZEN (frozen.json): the split must not change after tuning has started")
    embed = embed or ClipEmbedder()
    feats, missing = embed_all(rows, roots, patterns, embed, a.cache)
    dups = find_duplicates(rows, feats, a.threshold, a.frame_threshold)
    rows = apply(rows, dups)
    write_manifest(rows, out / "manifest_final.csv")
    if dups:
        write_manifest(dups, out / "duplicates.csv")
    (out / "missing_videos.txt").write_text("\n".join(missing) + ("\n" if missing else ""))
    info = {"videos_embedded": len(feats), "missing_or_unreadable": len(missing), "duplicates_removed": len(dups),
            "threshold": a.threshold, "frame_threshold": a.frame_threshold}
    (out / "dedup_report.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info, indent=1))
    if missing:
        print(f"warning: {len(missing)} videos missing or unreadable, see {out}/missing_videos.txt", file=sys.stderr)
    return rows, dups


if __name__ == "__main__":
    main()
