"""Opt-in prompt revision for V5. No changes to sampling, scoring or tool schemas."""
import json


def enabled(config):
    return config.get("prompt_version") == "v6"


SYSTEM = """Build a temporal scene graph from visual evidence. Track distinct instances across time. Subtitles provide context only.
Choose one tool per step. Use absolute seconds within the video. Describe people and objects by visible features in queries so each observer can identify them independently.
- tool_call('overview') starts the investigation. Map actors, objects and major changes across the video.
- tool_call('skim', start_time=0.0, end_time=12.0, query='Track the person in blue and the red cup.') discovers interactions across a window longer than 4 seconds. Skip skim for videos of 4 seconds or less.
- tool_call('focus', start_time=2.0, end_time=4.0, query='When does the red cup leave the table, if visible?') resolves one uncertain identity, interaction or boundary. Requests longer than {limit:g} seconds are clipped to the first {limit:g} seconds. Use the actual observed window.
- tool_call('answer') submits the graph when the main phases are covered and another observation is unlikely to change it. Reserve the final step for answer.
Times and entities above are examples. Revisit a window only for a specific unresolved question."""

GOAL = """Identify who did what to whom, where objects were supported or contained, and when each relation held. Keep separate occurrences distinct."""

STEP = """Step {step}/{maximum}. Check for missed phases, including the start and end. Address the gap most likely to change the graph, or answer if none remains. Output exactly two lines.
THOUGHT: <one brief observation or unresolved question>
ACTION: <one tool_call using the syntax above>"""

FINAL = "Final step. Submit now.\nTHOUGHT: Ready to consolidate observations.\nACTION: tool_call('answer')"

OVERVIEW = """Map the main phases in time order. Identify distinct actors, props, relevant surroundings and prominent spatial relations. Give timestamps for appearances, departures and changes in contact, possession or position. If only before and after states are visible, describe both and flag the gap. Do not assign numeric IDs."""

SKIM = """Answer the priority question first using only this window. Then include other clearly visible interactions and spatial relations in these same frames, without repeating findings. Compare consecutive frames for brief changes in contact, possession or state. Include new entities, support, containment, posture and simultaneous actions when visible.
For each relation, name both participants, the predicate and the first and last supporting times. Give one time for a single sighting. Separate repeated occurrences. Flag gaps without inventing an intervening action."""

FOCUS = """Resolve only the question above. Identify the relevant instances and cite supporting times. For a boundary, report first and last positive sightings and the nearest clear absences on either side, if visible. Distinguish clear absence from an inconclusive view. Do not extrapolate beyond the frames."""


def visual(task, window, timestamps, vocabulary, subtitles, query=None):
    parts = [window, "Frames in order, absolute seconds: " + ", ".join(timestamps),
             vocabulary, "Distinguish instances by visible features. Separate observations from uncertainty."]
    if subtitles:
        parts.append("Subtitle context only: " + subtitles)
    if query:
        parts.append("Priority question: " + query)
    return "\n".join(parts + [task])


def messages(system, user):
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def answer(video_id, meta, vocabulary, observations, catalog):
    identity = ("Preserve these IDs and categories. Use only these IDs for relations.\n" + json.dumps(catalog)
                if catalog else "Give each distinct actor, prop or relevant surface one integer ID. Merge aliases only when appearance and context support the same identity.")
    return messages(
        "Consolidate visual evidence into one temporal scene graph. Return only a valid JSON object with keys objects and relations_seconds. No Markdown or commentary.",
        f"""Video {video_id}. Metadata: {json.dumps(meta)}
{vocabulary}
Visual observations in absolute seconds:
{observations}

Include every supported relationship. Questions, guesses and co-occurrence alone do not establish a relation. Resolve conflicts using direct evidence for the same instances and time. Omit unresolved claims.
{identity}
Use lowercase predicates with spaces. Put the actor or supported object first, as in 'adult holding cup' and 'cup on table'. Use existing integer IDs only. Keep simultaneous predicates separate.
Use one entry per subject, object and predicate. Merge continuous evidence. Keep interrupted occurrences separate. Do not bridge uncertain gaps solely because the pair reappears. Use observed seconds without padding. For a single sighting repeat its timestamp. If none are supported, return an empty relations_seconds array.
Format example only:
{{"objects":[{{"object_id":1,"category":"adult"}},{{"object_id":2,"category":"cup"}}],"relations_seconds":[[1,2,"holding",[[1.5,4.0],[8.0,9.0]]]]}}""")


REPAIR = "Repair the JSON using the original evidence and schema. Preserve supported IDs, predicates and times. Add no new claims. Return only the corrected JSON object."

VERIFY = """Treat the proposed action as a hypothesis. Use yes for direct support, no for clear contradiction and unsure for occlusion, ambiguous identity or gaps. For one sighting repeat its timestamp. Otherwise use the first and last positive times. For no or unsure use none for both times."""

CATALOG = """Extract visible actors, props and contact surfaces. Assign sequential IDs from 1. Separate instances by stable visual cues without inventing attributes. Return JSON only, e.g. {"objects":[{"object_id":1,"category":"adult","desc":"blue shirt"}]}"""
UPDATE = """Return only clearly new instances, including distinct instances of known categories. Do not duplicate uncertain matches or reassign IDs. Return JSON only, e.g. {"new_objects":[{"category":"cup","desc":"red rim"}]}. If none, return {"new_objects":[]}."""

EXTRACT = """Extract affirmed relations only. Exclude questions, negations and guesses. Use null for unstated times. Return JSON only, e.g. {"triplets":[["adult","holding","cup",1.5,4.0]]}."""
