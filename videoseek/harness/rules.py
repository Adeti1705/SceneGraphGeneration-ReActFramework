"""--output_rules switch: two small output fixes seen in Test 2.

1. "others": 175 predictions used the category "other(s)", only 2 were correct
   (humans use it in 66 of 3,618 train relations). Relations touching such an object are dropped.
2. Direction: passive predicates ("cup held by adult") are turned around ("adult holding cup").
"""
import re

OTHER_WORDS = {"other", "others", "other object", "other objects", "object", "thing", "something"}

PASSIVE = {
    "held by": "holding", "carried by": "carrying", "worn by": "wearing", "ridden by": "riding",
    "pushed by": "pushing", "pulled by": "pulling", "fed by": "feeding", "kissed by": "kissing",
    "hugged by": "hugging", "touched by": "touching", "opened by": "opening", "closed by": "closing",
    "cut by": "cutting", "eaten by": "eating", "thrown by": "throwing", "caught by": "catching",
    "picked by": "picking", "picked up by": "picking", "watched by": "looking at",
    "looked at by": "looking at", "played with by": "playing with", "under": "on",
}


def apply_output_rules(graph: dict):
    report = {"others_removed": [], "direction_swapped": []}
    objs = graph.get("objects") or []
    other_ids = set()
    for o in objs:
        if isinstance(o, dict) and str(o.get("category", o.get("label", ""))).strip().lower() in OTHER_WORDS:
            other_ids.add(o.get("object_id", o.get("id")))
    out = []
    for r in graph.get("relations_seconds") or []:
        if not (isinstance(r, (list, tuple)) and len(r) >= 4):
            out.append(r)
            continue
        s, o, p = r[0], r[1], re.sub(r"[_\-\s]+", " ", str(r[2])).strip().lower()
        names = {str(s).strip().lower(), str(o).strip().lower()}
        if s in other_ids or o in other_ids or names & OTHER_WORDS:
            report["others_removed"].append([s, p, o])
            continue
        if p in PASSIVE:
            report["direction_swapped"].append([[s, p, o], [o, PASSIVE[p], s]])
            s, o, p = o, s, PASSIVE[p]
        out.append([s, o, p] + list(r[3:]))
    graph["relations_seconds"] = out
    if other_ids:
        graph["objects"] = [x for x in objs if not (isinstance(x, dict) and x.get("object_id", x.get("id")) in other_ids)]
    return graph, report
