"""Base fix 1: each tool reply ends with a short relation list that code reads.

Before, every overview / skim / focus reply was followed by a SEPARATE model call
(`extract_reply_triplets`, purpose "triplet_extract") that turned the prose into triplets.
That call was logging only (never shown to the agent) and cost 3.75 of ref's 13.25 calls per
video on dev80. Now the tool's own reply ends with the list, so no extra call is needed.

The list is cut out of the text the planner and the answer step see, so they get the same
prose as before. The full reply (with the list) stays in `vlm_reply_full` of the trajectory.
"""
from __future__ import annotations

import re

HEADER = "RELATIONS:"

INSTRUCTION = (
    "\n\nAt the very end of your reply, add a line with only the word RELATIONS: and then one line per "
    "relation you reported above, in exactly this form:\n"
    "subject | predicate | object | start-end\n"
    "Use seconds for start and end, taken from the frame timestamps (for example 3.0-7.5). "
    "If you cannot tell when it happens, write ? instead of start-end. "
    "Use the same names and predicates as in your text. Write nothing after this list."
)

_NUM = r"(\d+(?:\.\d+)?)"
_SPAN = re.compile(rf"^\s*\[?\s*{_NUM}\s*s?\s*(?:-|–|—|to|,)\s*{_NUM}\s*s?\s*\]?\s*$", re.IGNORECASE)
_ONE = re.compile(rf"^\s*{_NUM}\s*s?\s*$")


def _clean(cell: str) -> str:
    cell = re.sub(r"[`*]+", "", cell or "")
    return cell.strip().strip('"').strip("'").strip()


def _parse_time(cell: str):
    cell = _clean(cell).lower().replace("seconds", "").replace("sec", "")
    if not cell or cell in {"?", "none", "unknown", "n/a", "-"}:
        return None, None
    m = _SPAN.match(cell)
    if m:
        a, b = float(m.group(1)), float(m.group(2))
        return min(a, b), max(a, b)
    m = _ONE.match(cell)
    if m:
        return float(m.group(1)), float(m.group(1))
    return None, None


def split_relation_list(text: str):
    """Return (text_without_list, triplets, found).

    triplets: [[subject, predicate, object, start|None, end|None], ...] (same format as
    `extract_reply_triplets`, so the ledger and the interp scripts work unchanged).
    found: True when the LAST upper-case "RELATIONS:" header is followed by list rows (blank
    lines, code fences and a table rule are skipped). A title-case "Relations:" heading inside the
    prose is never taken as the list. If prose comes right after the header (before any row),
    the reply is left untouched (found=False) and the fallback call runs. Prose lines after the
    rows (a closing note) are kept in the text. So prose is never cut.
    """
    if not isinstance(text, str) or not text:
        return text, [], False
    lines = text.splitlines()
    head = None
    for i in range(len(lines) - 1, -1, -1):
        if re.match(r"^\s*[#*\s]*RELATIONS\s*:?\s*[*]*\s*$", lines[i]):  # case-sensitive on purpose
            head = i
            break
    if head is None:
        return text, [], False
    triplets, trailing = [], []
    for line in lines[head + 1:]:
        row = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", line).strip()
        if not row or row.startswith("```") or re.fullmatch(r"[|\s:\-]+", row):
            continue  # blank line, code fence, or a markdown table rule
        if row.count("|") < 2:
            if not triplets:
                return text, [], False  # prose right after the header: not our list
            trailing.append(line)  # a note after the list stays in the text
            continue
        cells = row.strip("|").split("|")
        if len(cells) < 3:
            continue
        s_, p_, o_ = (_clean(c) for c in cells[:3])
        if not s_ or not p_ or not o_ or s_.lower() == "subject":
            continue  # empty cells or the example header line
        start, end = _parse_time(cells[3]) if len(cells) > 3 else (None, None)
        triplets.append([s_, p_, o_, round(start, 2) if start is not None else None,
                         round(end, 2) if end is not None else None])
    prose = "\n".join(lines[:head] + ([""] + trailing if trailing else [])).rstrip()
    return prose, triplets, True
