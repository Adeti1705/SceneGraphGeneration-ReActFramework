"""Shared helpers for the S8 frame scorer (no model calls, no downloads)."""
from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))

from dedup import PATTERNS  # noqa: E402  (video file patterns per dataset)

DATASETS = ("vidor", "pvsg", "epic", "vidvrd", "svg2", "svg2test")
SHORT_SECONDS = 5.0      # "short" relation: shorter than this
SIGMA = 1.0              # soft boundary target: Gaussian with this spread (seconds)
EDGE = 0.5               # starts/ends this close to the video start/end are not boundaries


def safe_id(video_id: str) -> str:
    """VidOR "0001/2401075277" -> "0001_2401075277" (the file name the agent uses)."""
    return str(video_id).replace("/", "_")


def read_manifest(path) -> list:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def video_path(row: dict, roots: dict, patterns: dict | None = None):
    pats = dict(PATTERNS)
    pats.update(patterns or {})
    ds = row["dataset"]
    if ds not in roots or ds not in pats:
        return None
    fields = {k: (v or "") for k, v in row.items()}
    return Path(pats[ds].format(root=roots[ds], **fields))


def parse_kv(items) -> dict:
    return dict(x.split("=", 1) for x in (items or []))


def feature_path(feat_dir, dataset: str, video_id: str) -> Path:
    return Path(feat_dir) / dataset / f"{safe_id(video_id)}.npz"


def norm_word(s) -> str:
    return re.sub(r"[_\-\s]+", " ", str(s or "")).strip().lower()


def load_agent_module(name: str):
    """Import videoseek/harness/<name>.py by file path, so S8 tools use exactly the agent's code
    (the photo planner, the spatial word list) without importing the agent package (decord)."""
    path = REPO / "videoseek" / "harness" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"_agent_{name}", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj), encoding="utf-8")
    tmp.replace(path)


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def check_frozen(frozen_path, manifest_path=None, labels_path=None):
    """Stop unless the manifest (or the labels made from it) is exactly the frozen one."""
    if not frozen_path:
        return None
    fz = json.loads(Path(frozen_path).read_text())
    if manifest_path is not None:
        got = sha256_file(manifest_path)
        if got != fz["sha256"]:
            raise SystemExit(f"{manifest_path} is not the frozen manifest ({got[:12]} != {fz['sha256'][:12]})")
    if labels_path is not None:
        meta = Path(str(labels_path) + ".meta.json")
        got = json.loads(meta.read_text()).get("manifest_sha256") if meta.is_file() else None
        if got != fz["sha256"]:
            raise SystemExit(f"{labels_path} was not made from the frozen manifest (re-run labels.py)")
    return fz
