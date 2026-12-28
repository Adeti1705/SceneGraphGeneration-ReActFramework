# Harness v2: how to run

Branch `claude/harness-v2`. Why each change was made: `docs/HARNESS_V2_PLAN.md`.
The old base (`--harness_base`, Exp 1) is on branch `claude/harness-switches`; its flags are gone here.

**Without any new flag the agent is Aditi's agent exactly as before** (Pure ReAct, reference vocabulary, frame factor 1, extraction call after every tool reply). That is the `ref` run.

## Flags

| Flag | What |
|---|---|
| `--base_v2` | new base: relation list in each tool reply (no extraction call), time rule, honest focus window |
| `--time_pad 2` | seconds added on both sides of every final span (with `--base_v2`; `0` = off) |
| `--static_prior` | S1: spatial/state relations span the whole video |
| `--spatial_evidence 3` | S2: keep a spatial relation only if reported 3+ times |
| `--answer_guard` | S3: remove final relations no tool reported |
| `--focus_check 2` | S4: ≤2 code-chosen one-call checks of doubtful action relations |
| `--output_rules` | S5: no "others"; passive → active direction |
| `--entity_anchored` | S6 (existing) |
| `--frame_select scout` / `learned --frame_scorer <json>` | S7 / S8 (existing); `--frame_budget`, `--scan_features` as before |
| `--frame_sampling_factor 2` | S9 (existing) |
| `--predicate_definitions` | S10: relation-word definitions in the skim, focus and answer prompts |

Every setting is saved in `run_info.json` / `config_used.json`. Per video, `harness_log.json` has: relation lists found / missing / fallback calls, focus uses and clipped focus calls, guard removals, `post` (S2 drops, S4 checks with verdicts and new spans, S1 count, time pad), frames sent, the ledger.

## Setup (once)

```bash
git fetch origin
git checkout claude/harness-v2
pip install matplotlib            # plots of compare_runs
pip install open_clip_torch       # optional: CLIP features for S7 / S8
bash scripts/run_harness_v2.sh setup      # makes "datasets/PVSG dev80.json" if missing + smoke test (no API calls)
```
The smoke test must end with `ALL SMOKE TESTS PASSED`.

Keep `output/dev/ref` from Exp 1: with no flags this branch runs the same agent, so it stays the reference. Commit before every run: the script refuses to start with uncommitted changes in tracked files (`ALLOW_DIRTY=1` only for a test).

## Runs (in order)

```bash
# Step A: noise + new base (2 agent runs), then compare
bash scripts/run_harness_v2.sh ref2 base compare_base

# Step B: switches, each alone on the base
bash scripts/run_harness_v2.sh s1_static s2_spatial3          # offline replays of the base run: minutes, no calls
bash scripts/run_harness_v2.sh s3_guard s4_focus2 s5_rules s10_defs s6_anchored s9_factor2
bash scripts/run_harness_v2.sh stage0 s7_scout s8_learned
bash scripts/run_harness_v2.sh compare_switches

# Step C: base + every switch that was KEEP
BEST_FLAGS="--static_prior --focus_check 2" bash scripts/run_harness_v2.sh best compare_best

# Step D: once, on the 62 val videos, against Aditi's scored val run
BEST_FLAGS="..." REF_VAL=output/<aditi val run folder> bash scripts/run_harness_v2.sh val
```

More workers: `WORKERS=3 bash scripts/run_harness_v2.sh base` (one API key per worker). Model and judge: `MODEL=...`, `JUDGE=...` (defaults `agy/gemini-4-hydrogen-low` and `agy/gemini-helium-low`).

What one agent step of the script runs (for example `base`):
```bash
python evaluate_pvsg_benchmark.py --dataset_root ./datasets --gt_file "./datasets/PVSG dev80.json" \
  --datasets vidor,epic_kitchen,ego4d --split dev80 --model_name agy/gemini-4-hydrogen-low \
  --pure_react --vocab_mode reference --max_steps 10 --num_workers 1 --no_lenient_semantic \
  --output_dir output/dev/base --base_v2
python score_parallel.py --pred_dir output/dev/base --gt_file "./datasets/PVSG dev80.json" \
  --judge_model_name agy/gemini-helium-low --api_keys "$JUDGE_KEYS" --num_workers 1
python report_metrics.py --pred_dir output/dev/base --gt_file "./datasets/PVSG dev80.json"
```
`JUDGE_KEYS` defaults to `$NVIDIA_API_KEYS`, else a placeholder: `score_parallel.py` only checks that a key is set, and the agy judge does not use it.

An offline replay (`s1_static`, `s2_spatial3`) runs `tools/harness/replay_post.py` on `output/dev/base`, then `report_metrics.py`. These rules only change the final graph after the answer, so the result is exact; the labels do not change, so the saved judge results are reused.

## Reading the comparison

`output/harness/compare_*/results.md`: one row per run with strict and lenient recall, strict and lenient precision (per-video averages), paired differences with 95% intervals, model calls and extra calls, frames, focus uses, S4 checks, guard and S2 removals, and KEEP / DROP with the reason. Rule: lenient interval above 0; strict recall and both precisions not significantly lower; at most +2 calls per video, or at least 1 lenient point per extra call. Look at `ref2` vs `ref` first: it is the noise level.

## Stage 0 (offline, before S7 / S8)

`bash scripts/run_harness_v2.sh stage0` trains the frame scorer on the 258 non-dev train videos and writes `output/harness/coverage/coverage.md` (how many human relations get at least one frame at 8/16/24/32 frames, split by short/long and start/middle/end third).

## Send back

Every run folder: `run_info.json`, `config_used.json`, `metrics_report.json`, and per video `trajectory.json`, `harness_log.json`, `answer_log.json`, `scenegraph_raw.json`, `semantic_alignment.json`, `relation_diagnostics.json`. Plus `output/harness/`.

## Time

1 worker, about 1.5–2 min per video (ref took 105 s per video; the new base makes about 9.5 calls instead of 13.25). Step A ~4–5 h, Step B ~16 h (~6 h with 3 workers), Steps C and D ~2 h each.
