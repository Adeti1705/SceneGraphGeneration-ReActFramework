"""Which relation words are spatial (where things are) and which are actions (what someone does).

Used by the version 5 metrics (tools/harness/compare_runs.py: action precision/recall/F1,
spatial recall) and by S4 (it only checks actions). The PVSG spatial words agreed with Aditi:
beside, in, in front of, next to, on, over, hanging from, lying on, sitting on, standing on,
wearing. Every other PVSG word is an action. A few extra state words from other datasets
(VidOR/VidVRD: behind, above, beneath, ...) are also counted as spatial.
"""
from __future__ import annotations

import re

PVSG_SPATIAL = {
    "beside", "in", "in front of", "next to", "on", "over", "hanging from", "lying on",
    "sitting on", "standing on", "wearing",
}
OTHER_SPATIAL = {
    "inside", "near", "behind", "above", "below", "under", "beneath", "on top of", "attached to",
    "leaning on", "away", "toward", "left", "right", "front", "larger", "smaller", "taller",
    "next_to", "in_front_of", "faster", "slower",
}
SPATIAL_PREDICATES = PVSG_SPATIAL | {p.replace("_", " ") for p in OTHER_SPATIAL}


def norm_pred(p) -> str:
    return re.sub(r"[_\-\s]+", " ", str(p or "")).strip().lower()


def is_spatial(p) -> bool:
    return norm_pred(p) in SPATIAL_PREDICATES


def kind(p) -> str:
    return "spatial" if is_spatial(p) else "action"
