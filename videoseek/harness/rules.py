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


# --predicate_definitions switch (S10). Short definitions for PVSG relation words that the agent
# mixes up. Taken from the wrong-word cases of dev80 ref + 258 train videos (same pair, overlapping
# time, other word): the agent often writes a general word (holding, looking at, next to, on)
# where the annotators wrote the specific one: talking to -> looking at (10), cleaning -> holding (7),
# playing with -> looking at (7), closing -> holding (4), blowing -> looking at (4), on -> in (7),
# walking on -> in (5); and "in front of" (254 human uses) -> on / standing on / looking at (32).
PREDICATE_DEFINITIONS = (
    "Relation word guide (use the most specific word that is true):\n"
    "- Name the action done with an object, not only 'holding': cleaning, cutting, stirring, opening, closing, "
    "brushing, blowing, lighting, watering, throwing, pushing, pulling. 'holding' can be reported as well for the "
    "time the object is in the hand.\n"
    "- 'carrying' = holding while moving from one place to another; 'picking' = lifting it up; 'grabbing' = a quick grasp.\n"
    "- 'talking to' = a person speaking to another person; use it instead of 'looking at' when they talk.\n"
    "- 'playing with' = using a toy, ball or animal for fun; use it instead of 'holding' or 'looking at'.\n"
    "- 'looking at' only when looking is the main thing and no action word fits.\n"
    "- 'in front of' = a person or thing in front of another (for example adult in front of table, sink or stove "
    "while working there); 'next to' / 'beside' = side by side without contact.\n"
    "- 'on' = resting on top of a surface (cup on table); 'in' = inside a container or closed area (food in bowl, "
    "child in crib).\n"
    "- 'standing on' when still, 'walking on' / 'running on' when moving over a surface, 'sitting on', 'lying on'."
)
