# Harness: how to run (version 5)

Branch `claude/harness-v5` (started from `claude/harness-v2`). Why each change was made: `docs/HARNESS_V2_PLAN.md` (part "Version 5") and the explainer PDF (`notes/harness_plan_v2/Scene_graph_agent_versions_explained.pdf` in the svg2-implementation repo).

- **Without any flag the agent is Aditi's agent exactly as before** (the `ref` run).
- **Version 5** (`--base_v5`) is the new base, agreed by Aditi and Kanupriya.
- The flags of versions 3 and 4 are gone. Their code stays on branch `claude/harness-v2` (commit `9e44827`), and their runs stay in `output/dev`.

## What version 5 is

`--base_v5` = Aditi's agent with her tool prompts, plus:

| Change | What it does |
|---|---|
| No secretary call | the logging-only extraction call after every overview/skim/focus is not made (the agent never read it). About 9.5 model calls per video instead of 13.25 |
| No time rule | spans stay exactly as the agent wrote them: no 2 s pad, no frame-gap rule |
| Overview 8 photos | was 6 (4 for videos up to 15 s); now the same as a long skim and a focus |
| Direction line (S5 as prompt only) | the answer prompt says: write "adult holding cup", never "cup held by adult"; "cup on table", never "table under cup". No code rewrites the output |
| Honest focus | a focus reply says which seconds were really looked at (at most 4 s) |
| Never-seen-together check | code only, no model call: a final relation is removed when its subject and object never appear together in any one tool reply. A relation seen only once is kept |

The never-seen-together check on old runs (offline, dev80, lenient, tIoU 0.5):

| Run | Removed | Of them right | F1 per video (all relations) | Videos better / worse |
|---|---|---|---|---|
| Aditi ref | 78 of 1772 (1.0 per video) | 4 | 20.6 -> 20.8 | 24 / 4 |
| ref2 (rerun) | 100 of 1835 | 5 | 19.6 -> 19.9 | 25 / 3 |
| version 3 (without its pad) | 52 of 1264 | 1 | 21.4 -> 21.9 | 21 / 1 |

**On the version 5 measures it is about neutral** (Aditi ref, totals, one-to-one):

- action precision / recall / F1: 26.6 / 24.0 / 25.3 -> 27.1 / 23.5 / 25.2;
- spatial recall: 34.2 -> 33.9 (4 human relations lost, none gained).

It removes about one wrong relation per video and almost nothing right. It stays in the base as agreed. `ref_seen` and `v5_noseen` measure it again on the real version 5 run. If spatial recall drops there, turn it off with `--no_seen_check`.

**Removed for good:**

- the 2 s pad and the frame-gap rule;
- the secretary and its one-call batch version;
- S1 (static = whole video), S2 (spatial evidence), and S3 (the guard; replaced by the never-seen-together check);
- the S5 code rewrite, S9 (photos every 2 s), S10 (definitions);
- the in-reply relation list, and the old tiny learned frame scorer.

## Switches (each tested alone on `--base_v5`)

| Flag | Switch |
|---|---|
| `--focus_check 2` | **S4, new rules**: after the answer, at most 2 one-call looks at **short actions** (a span under 3 s), the span +- 2 s with 12 photos. "yes" re-times the span to the exact first and last photo where it is seen (no padding); "no" drops that span; "unsure" keeps it. Being seen once is never a reason to check or drop |
| `--frame_select scout` | **S7 start**: built-in change peaks (no training) |
| `--frame_select scores --frame_scores_dir DIR` | **S7 or S8**: photos from per-second score files (format below), for overview and skim |
| `--no_seen_check` | ablation: the base without the check (the script does this offline, see `v5_noseen`) |
| `--entity_anchored` | S6 (Aditi's): objects keep one id from first sight. Not part of this plan |

How the score photos are chosen (same number of photos as now):

1. half the photos evenly spread, with both window ends;
2. the strongest peaks of the score, at least 2 s apart, with **two photos per peak, 0.5 s before and 0.5 s after**, so the agent sees the moment before and after a change;
3. any photos left fill the biggest gaps.

Focus is not changed: its 8 photos in up to 4 s are already 0.5 s apart.

### Score file format (for S7 and S8)

One file per video, `DIR/<video_id>.json` (the video file name without `.mp4`):

```json
{"video_id": "0010_8610561401", "fps": 1, "t0": 0.5,
 "boundary": [0.02, 0.03, 0.61, 0.20, ...],
 "short": [0.01, 0.02, 0.40, ...],
 "active": [0.10, 0.12, 0.85, ...],
 "source": "s8 stage vidor100+pvsg100"}
```

- Value `i` is about time `t0 + i / fps` seconds.
- `boundary` = how likely a relation starts or ends there. `short` (optional) adds 0.5 x its value.
- A file with a single list called `"score"` also works. For S7, Aditi can write her action peaks this way.
- `evaluate_pvsg_benchmark.py` stops before the run if a video has no file.

Per video, `harness_log.json` records:

- the settings;
- focus uses and clipped focus calls;
- `post`: the relations removed by the check, and the S4 checks with verdicts and new spans;
- photos sent;
- `frame_scan` (method, score file, missing or not).

`answer_log.json` keeps the graph before the check (`graph_before_harness_post`).

## Setup (once)

```bash
git fetch origin
git checkout claude/harness-v5
git pull
pip install matplotlib            # plots of compare_runs
pip install open_clip_torch       # optional: CLIP features for scout
bash scripts/run_harness_v5.sh setup      # smoke test, no API calls: must end with ALL SMOKE TESTS PASSED
```

- Keep `output/dev/ref` and `output/dev/ref2`: they are the reference and the luck level.
- Version 5 runs go to `output/dev5/`.
- Commit before every run. The script refuses to start with uncommitted changes in tracked files (`ALLOW_DIRTY=1` is only for a test).

## Runs (in order)

```bash
# Step A5: version 5 base (1 agent run) + 2 offline replays (minutes, no calls), then compare with ref
bash scripts/run_harness_v5.sh v5_base ref_seen v5_noseen compare5_base

# Step B5: switches, each alone on the v5 base
bash scripts/run_harness_v5.sh v5_s4
bash scripts/run_harness_v5.sh v5_s7_scout
S7_SCORES=<folder of S7 score files> bash scripts/run_harness_v5.sh v5_s7
S8_SCORES=<folder of S8 score files> bash scripts/run_harness_v5.sh coverage5 v5_s8   # coverage5 = offline photo check
bash scripts/run_harness_v5.sh compare5_switches

# Overview test: version 5 with the old 6-photo overview (v5_base skimmed less: 2.25 vs 2.7 skims per video)
bash scripts/run_harness_v5.sh v5_ov6 compare5_overview

# Step C5: v5 base + every switch that was KEEP
BEST_FLAGS="--focus_check 2 --frame_select scores --frame_scores_dir <folder>" bash scripts/run_harness_v5.sh v5_best compare5_best
```

`ref_seen` = the check alone on Aditi's ref run. `v5_noseen` = the v5 base without the check. Both are offline replays.

### VidOR and VidVRD tuning sets (40 videos each)

They are made from the S8 split files (`manifest_final.csv` and `frozen.json`, made by `s8_frame_scorer`; Kanupriya sends them). The split is frozen before any tuning: `--frozen` refuses any other manifest.

```bash
python -m tools.harness.convert_to_pvsg_format --dataset vidor  --ann_root <vidor>/annotation \
    --video_root <vidor>/video  --manifest <manifest_final.csv> --frozen <frozen.json> --out_root ./datasets_v5
python -m tools.harness.convert_to_pvsg_format --dataset vidvrd --ann_root <vidvrd> \
    --video_root <vidvrd>/videos --manifest <manifest_final.csv> --frozen <frozen.json> --out_root ./datasets_v5
```

Then the same run names with `tune_vidor_` or `tune_vidvrd_` in front:

```bash
bash scripts/run_harness_v5.sh tune_vidor_ref tune_vidor_v5_base compare_tune_vidor
S8_SCORES=<folder> bash scripts/run_harness_v5.sh tune_vidor_v5_s8 compare_tune_vidor
bash scripts/run_harness_v5.sh tune_vidvrd_ref tune_vidvrd_v5_base compare_tune_vidvrd
```

The converter writes VidOR/VidVRD end frames as inclusive (their `end_fid` is exclusive), so the scorers read the same seconds as the dataset.

### Step D5: final test, ONCE, at the very end

```bash
BEST_FLAGS="..." REF_VAL=output/<Aditi's scored PVSG val run> FROZEN=<frozen.json> bash scripts/run_harness_v5.sh test5
```

It runs the best version 5 on:

- PVSG val (62 videos);
- VidOR test200 (a fixed random 200 of VidOR val minus PVSG);
- VidVRD test (200 videos);
- SVG2test (100 videos, open vocabulary, with `datasets/svg2test_gt.json` as before). Nothing was ever trained or tuned on it, so it shows how well everything carries over.

It also runs Aditi's agent on VidOR and VidVRD, and compares the two. Nothing is tuned on these.

**PVSG val is also reported on its clean 58 videos** (with `FROZEN` set). Four PVSG val Ego4D clips come from the same Ego4D recordings as four dev80 clips (PVSG names its clips `<recording uuid>_<n>`). dev80 and val stay as they are, because earlier runs used them, but the clean result leaves those 4 out. Any comparison can be limited the same way: `compare_runs.py --videos <frozen.json>:pvsg.test_clean`.

What one agent step runs (for example `v5_base`):

```bash
python evaluate_pvsg_benchmark.py --model_name agy/gemini-4-hydrogen-low --pure_react --vocab_mode reference \
  --max_steps 10 --num_workers 1 --no_lenient_semantic --dataset_root ./datasets --datasets vidor,epic_kitchen,ego4d \
  --gt_file "./datasets/PVSG dev80.json" --split dev80 --output_dir output/dev5/base --base_v5
python score_parallel.py --pred_dir output/dev5/base --gt_file "./datasets/PVSG dev80.json" \
  --judge_model_name agy/gemini-helium-low --api_keys "$JUDGE_KEYS" --num_workers 1
python report_metrics.py --pred_dir output/dev5/base --gt_file "./datasets/PVSG dev80.json"
```

- More workers: `WORKERS=3 bash scripts/run_harness_v5.sh v5_base` (one API key per worker).
- Model and judge: `MODEL=...`, `JUDGE=...` (defaults `agy/gemini-4-hydrogen-low` and `agy/gemini-helium-low`).
- `--split` now takes any split name in the GT file (`val`, `train`, `dev80`, `tune40`, ...), or `all`.

## Reading the comparison (`output/harness/compare5_*/results.md`)

One row per run:

- **Actions**: precision, recall and F1 at tIoU 0.5, and the F1 difference with its 95% interval. Both precision and recall should be high.
- **Spatial**: recall at tIoU 0.5 and its difference. Spatial precision is shown but not used, because the human labels miss many true spatial relations.
- A second table gives the same at tIoU 0.1 / 0.3 / 0.5.
- **flips**: human relations that became right / became wrong, with the luck p-value.
- F1 for all relations, recall, precision, wrong guesses, calls, photos, S4 checks, check removals.
- **KEEP / DROP with the reason.**

The rule (`--rule v5`, default): KEEP when all of these hold:

- action F1 is up, with its interval above 0;
- more relations became right than wrong, beyond luck (p < 0.05);
- spatial recall is not lower;
- at most +2 calls per video, or at least 1 point per extra call.

Look at `ref2` vs `ref` first: that is the luck level.

Aditi's ref run on dev80 with this split, for reference:

- action precision / recall / F1 @0.5: 26.6 / 24.0 / 25.3;
- spatial recall @0.5: 34.2 (precision 9.9).

## Send back

- **Every run folder:** `run_info.json`, `config_used.json`, `metrics_report.json`.
- **Per video:** `trajectory.json`, `harness_log.json`, `answer_log.json`, `scenegraph_raw.json`, `semantic_alignment.json`, `relation_diagnostics.json`.
- **Plus** `output/harness/`.

## Time

- **One run:** 1 worker, about 1.5 min per video, ~2 h for dev80.
- **Step A5:** ~2 h (one agent run; the replays take minutes).
- **Step B5:** 4 agent runs, ~8 h (~3 h with 3 workers).
- **Step C5:** ~2 h.
- **Tuning sets:** 40 videos, ~1 h per run.
- **Step D5:** ~12 h with 1 worker (62 + 2 x 200 + 2 x 200 videos).

## Version 7: the informed agent (look and decide)

Explained step by step, with one real video, in `notes/harness_plan_v2/Version7_walkthrough.pdf`
(kanu2704/svg2-implementation). Code: `videoseek/v7/` (switch `--v7`; every other run is unchanged).

**The pipeline, in order:**

1. **Code measures the change** (no model call): a per-second change signal (the built-in 1 fps scan
   used by S7 scout, or an S8/S7 score file when `V7_SCORES` is set) becomes the **change map**:
   strong and weak peaks, quiet stretches, scene cuts.
2. **Code prepares the start:** backbone frames spread evenly (about one every 8 s, both ends), an
   empty **notebook**, and the **budget** (default 4 looks, frames = 16 + 0.4 x seconds, 32 to 72).
3. **Look 1 (overview):** ONE call sees the backbone frames + change map + budget. For every frame
   it reports the entities it sees and every state and action, registers entities with IDs
   (E1, E2, ...), and chooses its next move.
4. **Code writes the notebook:** one mark per relation per frame (yes / no / unclear; "no" = not
   listed while both entities are visible). It also lists what is OPEN: actions seen in one frame,
   starts or ends that are still rough.
5. **Look 2, 3, ...:** ONE call per look checks up to 6 windows the agent chose (start, end, 3 to 10
   frames, a question each), with the change map, notebook and budget. It reports every frame and
   chooses again, until it answers or the budget is spent. There is no planner call and no answer call.
6. **Code builds the graph from the notebook:** an action's piece runs half-way to the nearest frame
   where it is not seen; a state joins across frames until a frame shows it is not there; a single
   sighting is never thrown away (it runs half-way to its neighbouring frames). No limit on how far
   half-way reaches (`--v7_action_cap N` would limit each side of an action to N s; off).

**Pilot:** 40 dev80 videos fixed before any run (`scripts/v7_pilot40.txt`: per source, the 1st, 3rd,
5th, ... of the sorted ids: 20 VidOR, 10 EPIC, 10 Ego4D).

```bash
git pull
bash scripts/run_harness_v5.sh setup7                  # V7 tests, no API calls (about 1 minute)
bash scripts/run_harness_v5.sh v7 compare7 report7 publish7   # run on the 40, score, compare, write and PUSH results/v7_pilot40
```

`compare7` compares version 7 with the version 5 base (`output/dev5/base`) and with Aditi's agent
(`output/dev/ref`) on the same 40 videos (`--videos scripts/v7_pilot40.txt`), with the version 5 rule.

**Results go straight to GitHub** (`publish7` commits and pushes `results/v7_pilot40/`; nothing to
download or send). **What it holds:** `README.md` (totals, the comparison tables, one line per video),
and, for every 3rd video of the list plus 1155_5810255954 and 1011_8212773822 (16 videos), the full
record in `videos/<source>/<id>/steps.md`: the change map, the start, every
look (why it was chosen, its windows, the frames shown, what the agent reported for each frame, what
it accepted, its next move), the notebook after every look, the final graph and the score against
the human labels, plus `harness_log.json` (every notebook), `trajectory.json` (every prompt and
reply), `scenegraph_raw.json`, `evaluation.json`, `relation_diagnostics.json`,
`semantic_alignment.json`, `video_info.json`. The other 24 videos keep their score files
(`evaluation.json`, `video_info.json`, `scenegraph_raw.json`, `relation_diagnostics.json`).
The report stops if anything looks like an API key.

**Options:** `--v7_looks` (default 4), `--v7_frame_budget` (auto or a number),
`--v7_max_frames_per_look` (default 32). If the model refuses many images in one call:
`V7_MAX=24 bash scripts/run_harness_v5.sh v7` (use a new output folder, or delete `output/dev7/v7` first).
