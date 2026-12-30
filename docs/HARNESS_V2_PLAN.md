# Harness v2: new base and switches

Branch `claude/harness-v2`, built on `claude/harness-switches`. That branch stays as it was, so Exp 1 (dev80 `ref` vs `base`, commit `1011a8f`) can still be rerun.
How to run: `docs/HARNESS_RUNBOOK.md` and `scripts/run_harness_v5.sh` (version 5; branch `claude/harness-v5`).

## Version 5 (30 Dec): agreed by Aditi and Kanupriya, replaces versions 3 and 4

**Why.** Every time rule (the 2 s pad of version 3, the frame-gap rule of version 4) moves the
agent's times by a rule we chose instead of the agent finding the right moment. So version 5 has
no time rule at all, and the time is attacked where it goes wrong: which photos the agent sees.

**The base (`--base_v5`):**

1. **No secretary call** after each reply (the agent never read it): about 9.5 calls per video.
2. **No time rule**: spans exactly as the agent wrote them.
3. **Overview 8 photos**, the same as a long skim and a focus.
4. **S5 as prompt only**: one direction line in the answer prompt ("adult holding cup", never
   "cup held by adult"), so subject and object do not flip. No code rewrite.
5. **Honest focus** (kept).
6. **Never-seen-together check** (code only): remove a final relation whose subject and object
   never appear together in any one tool reply. A relation seen once is kept (one look may be the
   only time it was visible). Offline on Aditi's ref: 78 removed, 4 of them right; F1 (all
   relations, per video) 20.6 -> 20.8, 24 videos better / 4 worse. On the version 5 measures it is
   about neutral: action F1 25.3 -> 25.2, spatial recall 34.2 -> 33.9. Kept as agreed; measured
   again on the real run (ref_seen, v5_noseen).

**Removed:** the 2 s pad, the frame-gap rule, the secretary (also its batch version), S1, S2,
S3 (replaced by the check), the S5 code rewrite, S9, S10, the relation list, the old learned
scorer. The version 4 branch work was never run and is not pushed.

**Switches on the v5 base:**

- **S4, new rules** (`--focus_check 2`): only short actions (< 3 s); re-time to the exact first/last
  photo; drop only on a clear "no"; never because a relation was seen once.
- **S7 (Aditi)**: photo choice from action peaks. `--frame_select scout` is a built-in start; her own
  method plugs in as score files (`--frame_select scores --frame_scores_dir`).
- **S8 (Kanupriya)**: a trained frame scorer (`s8_frame_scorer/`), the same score-file format.
  Staged training from VidOR, weights saved at 50% and 100% of each dataset, each stage trained
  on all data so far, mixed evenly.

**How results are read now (`compare_runs.py --rule v5`):**

- actions: precision, recall and F1 (both should be high);
- spatial relations: recall only (the human labels miss many true spatial relations, so precision
  is shown but not used);
- at tIoU 0.1 / 0.3 / 0.5.

KEEP = action F1 @0.5 up beyond its interval, flips beyond luck, spatial recall not lower, call
budget.

**Data roles (no video in two roles; near-duplicates removed from train/tune, never from test):**

- **frame scorer training:** PVSG train minus dev80, VidOR train minus PVSG minus 300 held out,
  VidVRD 700, EPIC-KITCHENS-100 train minus the 17 people of dev80/PVSG val, optional SVG2 subset;
- **tuning:** dev80, VidOR 300 (agent: fixed 40), VidVRD 100 (agent: fixed 40), SVG2 500 (S8 only);
- **final test, once:** PVSG val 62, VidOR val minus PVSG (agent: fixed 200), VidVRD test 200,
  SVG2test 100.

## Update (29 Dec): version 4 replaces the version 3 base below (history)

The full story, every result and every conclusion: `notes/harness_plan_v2/Scene_graph_agent_versions_explained.pdf` in the svg2-implementation repo.

**What Step A (version 3, `--base_v2`, sections 2-3 below) showed:**

- **Cheaper:** 8.43 calls per video instead of 13.25, and 61 s instead of 105 s per video.
- **More precise:** lenient precision 16.3 -> 22.2.
- **Recall did not move:** 31.0 -> 31.3, for two reasons:
  - **The in-reply relation list changed the model's replies.** They got 37% shorter, mentioned 34 relations per video instead of 80, the planner skimmed less, and the answer wrote 16 relations instead of 22. It really lost relations: 76 became wrong and 37 became right.
  - **The 2 s time rule worked** (+4.7), but 2 s is a number we chose.

**Version 4 (`--base_v4`):**

1. **Aditi's tool prompts unchanged**, so no relation list. Only the planner's focus line adds "a longer window is cut to its first 4 s".
2. **No per-reply extraction call.** The agent never read it. About 9.5 calls per video.
3. **The frame-gap rule instead of the 2 s.**
   - 100% of the agent's start and end times sit exactly on a frame it was shown, so the real boundary lies in the gap around it.
   - Each end moves halfway to the neighbouring shown frame. No chosen number, no human labels, and the move shrinks by itself when frames are denser.
   - Offline on ref: 31.0 -> 35.6 lenient, 20.6 -> 23.9 strict; 52 relations became right, 8 became wrong.
4. **Honest focus** (kept).
5. **One end-of-video extraction call**, only when S2, S3 or S4 is on.

**Switch changes:**

- **S9 is now time-based skim photos** (`--skim_frame_every 2`). `--frame_sampling_factor` is capped at 8 photos per call and changed almost nothing.
- Short actions get the time right 19% of the time with photos 1-3 s apart, and 0% beyond 5 s. A third of the time misses are the right action at the wrong moment, a median 10.8 s away. So the photo switches (S9, S7, S8) go first.

**New keep rule (`compare_runs.py --rule f1`):**

- F1 per video is up, with its interval above 0;
- more human relations became right than wrong, beyond luck (sign test p < 0.05);
- wrong guesses per video did not go up;
- the call budget holds.

Under this rule:

- **The old base would DROP:** F1 did not go up, and it made 4 more wrong guesses per video.
- **Version 3 would DROP:** F1 went up, but as many relations became wrong as right. Its gain came from writing less.

## 1. Why a new base: what Exp 1 showed

dev80 (80 train videos), same judge (`agy/gemini-helium-low`), old base = `--harness_base`.

| Measure | ref | old base | Change [95% CI] |
|---|---|---|---|
| Triplet recall @0.5, lenient | 31.0 | 34.7 | +3.7 [+0.9, +6.6] |
| Triplet recall @0.5, strict | 20.6 | 23.4 | +2.8 [+0.2, +5.4] |
| Precision, lenient | 16.3 | 15.2 | −1.2 [−2.8, +0.4] |
| Precision, strict | 10.4 | 10.3 | −0.1 [−1.5, +1.3] |
| **Model calls per video** | **13.25** | **22.76** | **+9.5** |
| Frames per video | 27.7 | 73.6 | ×2.7 |
| Input tokens per video | 62.7k | 152.5k | ×2.4 |
| Wall time per video | 105 s | 172 s | +64% |

Recall went up a little, precision did not, and the cost nearly doubled. The base wrote 347 more relations, but only 25 more were right. Where the old fixes went wrong:

| Old fix | What happened | Keep? |
|---|---|---|
| B1 focus fix (verify list + answer refused once + 8 s / 2 fps focus, ≤3 checks) | focus 0.05 → 2.83 uses per video, 3 calls each (planner + vlm + extraction) = most of the +9.5 calls. Relations found **only** by focus were right **5%** of the time (8 of 152); relations focus **confirmed** after another tool had seen them were right about **28%**. | No. Replaced by S4 (see below). |
| B2 reply memory ("include every triplet … reported once are still valid") | Relations reported once are right **6.8%** of the time (twice 10.2%, 3+ times 20.2%). Telling the answer step to keep them all lowers precision. | No |
| B3 name mapping (+1 model call) | 98–99% of final words were already PVSG words in **both** runs; it renamed 0.01 objects per video. The real naming errors are meaning errors ("wooden spoon" for spatula), which spelling rules cannot fix. It also works against lenient scoring, which already accepts synonyms. | No |
| B4 answer guard | Removed 2.2 relations per video; relations no tool reported are right 5.4% of the time. Small effect. | As a switch (S3) |

Where the misses are (old base, 930 human relations, lenient): right 33.7%; **right words but time weak (tIoU 0.1–0.5) 22.5%**; **right words, time wrong (< 0.1) 17.7%**; relation word wrong 10.4%; pair never written 7.1%; object never used 7.0%; pair only reversed 1.6%. Of the timing misses, 36% are spans **too short inside** the human span. The agent sees about one frame every 4 s in skim, so its spans start and end on a frame.

## 2. The new base (`--base_v2`)

| # | Change | What it does | Cost |
|---|---|---|---|
| 1 | Relation list in each tool reply | overview / skim / focus end their reply with `RELATIONS:` and one `subject \| predicate \| object \| start-end` line per relation. Code reads it into the ledger and cuts it out of the text the planner and answer see. This replaces Aditi's separate logging-only extraction call after every tool reply (3.75 of ref's 13.25 calls per video). If a reply has no list, the old extraction call runs for that reply only (logged as `fallback_extract_calls`). | **−3.75 calls per video** |
| 2 | Time rule (`--time_pad 2`) | every final span is widened by 2 s on both sides (about half the skim frame gap), clipped to the video, overlaps merged | 0 calls |
| 3 | Honest focus window | a focus call still covers at most 4 s, but the reply now starts with what was really seen: `[Focus looked only at 9.0s to 13.0s (you asked for 9.0s to 17.0s; …)]`, and the step prompt says longer windows are cut. Before, a 9 s request was silently cut to 4 s (Aditi's trajectory analysis: 3.9 s seen of 8.8 s asked). | 0 calls |
| 4 | Engineering | `git_dirty` now ignores untracked files (the `output/` folders made **every** earlier run read `git_dirty: true`) and lists changed files; the run script refuses to start with uncommitted changes; `pvsg_benchmark_summary.json` no longer names a judge when it did not judge (it said `llama-3.3-70b` for agy-judged runs); `--frame_sampling_factor` is passed through (kept from the old branch) | 0 |
| — | Removed | B1 verify list + answer refusal + 8 s / 2 fps focus, B2 reply memory, B3 name mapping and its model call. The ledger only **matches** final relations to tool reports (spelling, plural, verb form) for S2–S4; it never renames the output. | −1 call (name mapping) |

**Expected on dev80** (offline replay of the time rule on the ref run, `tools/harness/replay_post.py`; precision = right / all written, pooled over videos):

| | Lenient R@0.5 | Strict R@0.5 | Precision (lenient, pooled) | Calls per video |
|---|---|---|---|---|
| ref as written | 31.0 | 20.6 | 14.6 | 13.25 |
| ref + time rule 2 s | **35.8** | **24.4** | **16.9** | — |
| old base | 34.7 | 23.4 | 13.4 | 22.76 |
| new base (expected) | ≈ 35.8 | ≈ 24.4 | ≈ 16.9 | **≈ 9.5** |

Same check on the other 258 train videos (Aditi's train run): 35.1 → **40.8** lenient, 21.8 → **25.2** strict, 15.9 → **18.6** precision.

The relation list may change the tool replies a little, so the real base run is still needed. With no flag, the agent is Aditi's agent exactly as before: `ref` and the smoke test check this.

## 3. The switches (each tested ALONE on the new base)

| # | Flag | What it does | Interp problem | Extra calls | How tested |
|---|---|---|---|---|---|
| S1 | `--static_prior` | spatial/state relations (on, next to, in, wearing, sitting on …) span the whole video | F5 time wrong (long spatial relations cut into pieces) | 0 | **offline replay** of the base run (exact, minutes). On ref: 35.8 → 38.2 lenient, precision 16.9 → 17.9 |
| S2 | `--spatial_evidence 3` | keep a spatial relation only if the tools reported it 3+ times | too many spatial relations: 61% of old base output, 9.1% right | 0 | **offline replay**. On ref: precision 14.6 → 20.1, lenient recall 31.0 → 26.1 (costs recall) |
| S3 | `--answer_guard` | remove final relations no tool reported (+1 prompt line) | A7 made-up relations (0.1% of output) | 0 | agent run |
| S4 | `--focus_check 2` | after the answer, code picks ≤2 doubtful **action** relations (reported by ≤1 tool reply, or shorter than 2 s) and sends ONE direct look each (no planner): 8 s window, 8 frames. **No** → drop that span; **yes** → keep, re-time a ≤6 s span to the first/last frame seen; **unsure** → keep. Never adds. | F5 start/end of short actions; Aditi's 3 focus problems (barely used, silently cut, re-looks at skimmed parts) | **≤ +2** | agent run |
| S5 | `--output_rules` (existing) | no "others" relations; passive → active direction | A8 "others" (175 predictions, 2 right); A6 direction | 0 | agent run |
| S6 | `--entity_anchored` (existing) | object ids fixed at first sight | F1 renamed/merged (43 of 150 cases); A4 identity | ≈ +3.75 (one catalog call per tool reply) | agent run |
| S7 | `--frame_select scout` (existing) | frames where the video changes, start and end always covered | F0 never looked at (EPIC 27%, short 30%) | 0, same frame count | agent run (after `stage0`) |
| S8 | `--frame_select learned` (existing) | the same, change score learned on the 258 non-dev train videos | F0 | 0, same frame count | agent run |
| S9 | `--frame_sampling_factor 2` (existing) | more frames per call (reference point for "more frames") | F0 / F1 | 0 calls, more frames | agent run |
| S10 | `--predicate_definitions` (new) | short definitions of relation words that get mixed up, in the skim, focus and answer prompts | F4 wrong word (10.4% of base misses). Found: the agent writes a general word where annotators wrote the specific one: talking to → looking at (10), cleaning → holding (7), playing with → looking at (7), closing → holding (4), blowing → looking at (4), on → in (7); "in front of" (254 human uses) → on / standing on / looking at (32) | 0 | agent run |

Left out on purpose: F3 "described but not written" (4%): those are mostly relations said once, which are right 6.8% of the time, so chasing them costs precision (this is what reply memory did). F2 object missing (0–1%): too small. Picking the wrong PVSG word for an object (part of F1): needs a better naming step, not a switch.

## 4. Decision rule (`tools/harness/compare_runs.py`)

A run is **KEEP** against its reference when all hold:
1. the lenient Triplet R@0.5 difference has its 95% bootstrap interval above 0;
2. strict recall is not significantly lower (its interval reaches 0 or above);
3. strict and lenient precision are not significantly lower;
4. model calls rise by at most 2 per video; a run with more extra calls needs at least 1 lenient point per extra call. (The old base, +9.5 calls for +3.7 points, fails this.)

Noise: temperature is 0.2, so **run ref twice** (`ref` exists, `ref2` is new). `compare_base` shows ref2 vs ref next to base vs ref.

## 5. Order of work

| Step | Runs | Agent runs | Time (1 worker, ~1.5–2 min per video) |
|---|---|---|---|
| A | `ref2`, `base`, then `compare_base` | 2 | ~4–5 h |
| B | `s1_static`, `s2_spatial3` (offline); `s3_guard`, `s4_focus2`, `s5_rules`, `s10_defs`, `s6_anchored`, `s9_factor2`; `stage0`, `s7_scout`, `s8_learned`; then `compare_switches` | 8 | ~16 h (~6 h with 3 workers and 3 keys) |
| C | `best` = base + every KEEP switch, `compare_best` | 1 | ~2 h |
| D | `val` once (62 videos) against Aditi's val run | 1 | ~2 h |

Send back: every run folder (`run_info.json`, `config_used.json`, `metrics_report.json`, per video `trajectory.json`, `harness_log.json`, `answer_log.json`, `scenegraph_raw.json`, `semantic_alignment.json`, `relation_diagnostics.json`) and `output/harness/`.

## 6. Files

| File | What |
|---|---|
| `videoseek/harness/reply_list.py` | base fix 1: the `RELATIONS:` instruction and parser |
| `videoseek/harness/post.py` | S2, S1 and the time rule on the final graph |
| `videoseek/harness/focus_check.py` | S4 |
| `videoseek/harness/rules.py` | S5 and the S10 definitions |
| `videoseek/harness/ledger.py` | what the tools reported (matching only); S3 guard |
| `videoseek/harness/frames.py` | S7 / S8 (unchanged) |
| `videoseek/scenegraph_agent.py`, `videoseek/tools/scenegraph_tools.py`, `evaluate_scenegraph.py`, `evaluate_pvsg_benchmark.py` | wiring and flags |
| `videoseek/interpretability_log.py` | `git_dirty` fix, `git_dirty_files` |
| `tools/harness/replay_post.py` | offline replay of S1 / S2 / time rule on a finished run (no calls) |
| `tools/harness/compare_runs.py` | new decision rule, calls and precision columns |
| `tests/test_harness_smoke.py` | no API calls; `python -m tests.test_harness_smoke` |
| `scripts/run_harness_v2.sh` | one command per experiment |
