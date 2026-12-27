# Harness base + switches: runbook

Branch `claude/harness-switches` (from `301dfbf`). Plan: `notes/harness_plan/harness_plan.pdf`
in the svg2-implementation repo. Every change is derived from the interp tests (Tests 1-5, Test 4, F3 check).

**Without any new flag, the agent behaves exactly as before** (Aditi's Pure ReAct, reference
vocabulary, frame factor 1). The new base is turned on with `--harness_base`.

## What changed

### New base (`--harness_base`)
| Fix | What it does | Interp evidence |
|---|---|---|
| B1 focus fix | step prompt explains when to use focus; a "to verify" list (short actions, no exact time, seen once) is shown to the planner; `answer` is refused **once** while that list is not empty; focus clip up to 8 s at 2 fps; max 3 focus checks per video; never more than `--max_steps` | focus used 0.1 times per video (2% of steps); F0 short relations 30% |
| B2 reply memory | every tool reply's triplets go into a ledger (times merged over all replies; overview `[0,0]` = no time); the ledger is shown to the answer step | F3: relations said once dropped 32%; early steps dropped 17.5% |
| B3 name mapping | reply and final names are mapped to PVSG words in code (plural, verb form, word inside, people words); leftovers go to ONE batched model call per video; never maps to `others` | Test 2: 96% / 94% of unsupported predictions are renamings; Test 5: renamed 43 of 150 |
| B4 answer guard | a final relation that no tool reply described is removed and logged | Test 2: made-up triplets at the answer step. Replay on the 40 dev videos: removes 87 relations, of them 1 of 86 strict hits |
| B5 engineering | `--frame_sampling_factor` is now a real flag of `evaluate_pvsg_benchmark.py` (it was only in an uncommitted local copy: all earlier runs have `git_dirty: true`); all switches are recorded in `run_info.json` / `config_used.json`; per video `harness_log.json` (focus use, gate refusals, mapping, guard removals, frames, ledger) | run_info of interp40_base / interp40_I3 / val |

Note on `config/prompts_scenegraph.yaml`: the file does not exist, so the system prompt has
always been empty. That is kept (fair comparison); `system_prompt_file_present` is recorded.

Remove one fix at a time (Exp 1b): `--no_focus_fix`, `--no_reply_memory`, `--no_name_mapping`, `--no_answer_guard`.

### Switches
| Switch | What it does |
|---|---|
| `--entity_anchored` | (existing) catalogue of objects with ids |
| `--output_rules` | drop relations with `others`; turn passive predicates around (`cup held by adult` -> `adult holding cup`) |
| `--frame_select scout` | 1 fps scan, busy score = 1 - similarity to neighbours; overview: first + last second, scene middles, peaks; skim: window ends, 3 frames around each peak, a frame at least every 15 s |
| `--frame_select learned --frame_scorer <json>` | same selection, score from a tiny model trained on train videos minus the 40 dev videos |
| `--frame_budget matched` (default) / `adaptive` | matched = same frame count as uniform; adaptive = count follows the busy moments (max 2x) |
| `--scan_features auto/clip/pixels` | CLIP if `open_clip_torch` (or `transformers`+`torch`) is installed, else pixel features; the one used is logged |
| `--frame_sampling_factor 2` | (reference switch, Exp 3) |

## Files
- `videoseek/harness/ledger.py`: ledger, name mapping, guard, to-verify list
- `videoseek/harness/frames.py`: scan + scout / learned selection
- `videoseek/harness/rules.py`: `--output_rules`
- `videoseek/scenegraph_agent.py`, `videoseek/tools/scenegraph_tools.py`, `evaluate_scenegraph.py`, `evaluate_pvsg_benchmark.py`: wiring
- `tools/harness/coverage_check.py` (Stage 0), `train_frame_scorer.py`, `compare_runs.py`
- `tests/test_harness_smoke.py`: no API calls; run `python -m tests.test_harness_smoke`

## Setup (once)
```bash
pip install matplotlib            # plots of compare_runs
pip install open_clip_torch       # optional: CLIP features for the frame scan
python -m tests.test_harness_smoke   # must end with ALL SMOKE TESTS PASSED
```

## Sets
- **dev80** = 80 train videos: the 40 interp40 videos + 40 more picked at random (seed 1, no
  filter) from the rest of train; 40 VidOR, 20 EPIC, 20 Ego4D (`tools/harness/dev80_videos.json`).
  All agent experiments run here. Make the split file once:
  `python -m tools.harness.make_split --gt_file "./datasets/PVSG dataset.json" --out "./datasets/PVSG dev80.json"`
- **rest of train** = 258 videos, only to train the frame scorer (offline)
- **val** = 62 videos, used ONCE at the end (Exp 5)

Common part of every dev command (call it `COMMON`):
```bash
python evaluate_pvsg_benchmark.py --dataset_root ./datasets --gt_file "./datasets/PVSG dev80.json" \
  --datasets vidor,epic_kitchen,ego4d --split dev80 --model_name agy/gemini-4-hydrogen-low \
  --pure_react --vocab_mode reference --max_steps 10 --num_workers 1 --no_lenient_semantic \
  --output_dir output/dev/<NAME> <FLAGS>
```
After each run, score it the same way as interp40_base (judge `agy/gemini-helium-low`), then:
```bash
python report_metrics.py --pred_dir output/dev/<NAME> --gt_file "./datasets/PVSG dev80.json"
```

## Experiments (in order)
| Exp | NAME | FLAGS |
|---|---|---|
| 0 | (offline) | see Stage 0 below: no API calls |
| 1 | `ref` | *(none)*: this branch with Aditi's settings; on its 40 interp40 videos it should be close to interp40_base (lenient 28.1) |
| 1 | `base` | `--harness_base` |
| 1b | `base_no_focus` | `--harness_base --no_focus_fix` |
| 1b | `base_no_memory_mapping` | `--harness_base --no_reply_memory --no_name_mapping` |
| 1b | `base_no_guard` | `--harness_base --no_answer_guard` |
| 2 | `base_anchored` | `--harness_base --entity_anchored` |
| 2 | `base_rules` | `--harness_base --output_rules` |
| 3 | `base_best` | `--harness_base` + every switch kept in Exp 2 |
| 4 | `scout` | best so far + `--frame_select scout` |
| 4 | `learned` | best so far + `--frame_select learned --frame_scorer output/harness/frame_scorer.json` |
| 4 | `scout_adaptive` | best so far + `--frame_select scout --frame_budget adaptive` |
| 4 | `factor2` | best so far + `--frame_sampling_factor 2` (more frames, reference point) |
| 5 | val | best combination ONCE on `--gt_file "./datasets/PVSG dataset.json" --split val` + Aditi's val run as reference |

Compare after each experiment (KEEP / DROP is printed):
```bash
python -m tools.harness.compare_runs --reference output/dev/ref \
  --runs output/dev/base output/dev/base_no_focus output/dev/base_no_memory_mapping output/dev/base_no_guard \
  --out output/harness/compare
```
Decision rule: KEEP when the paired lenient Triplet R@0.5 interval (95% bootstrap) is above 0
and strict recall and relation precision do not fall.

## Stage 0 (offline, before Exp 4)
```bash
python -m tools.harness.train_frame_scorer --dataset_root ./datasets --gt_file "./datasets/PVSG dataset.json" \
  --split train --exclude_run output/dev/ref --out output/harness/frame_scorer.json
python -m tools.harness.coverage_check --dataset_root ./datasets --gt_file "./datasets/PVSG dataset.json" \
  --split train --dev_run output/dev/ref --frame_scorer output/harness/frame_scorer.json \
  --budgets 8,16,24,32 --out output/harness/coverage
```
`coverage.md` shows, at equal frame counts, how many human relations get at least one frame,
split by short/long and start/middle/end third. The learned row is shown on dev only (it was
trained on the rest). Run Stage 0 after `output/dev/ref` exists (it gives the 80 dev ids). The trainer prints a cross-validated AUC for learned vs busy-only.

## Send back
For every run folder: `run_info.json`, `config_used.json`, `metrics_report.json`, and per video
`trajectory.json`, `harness_log.json`, `scenegraph_raw.json`, `relation_diagnostics.json`.
Plus `output/harness/` (coverage, scorer, compare).

## Time (1 worker, about 2 min per video for ref, 3 min for the base)
ref ~2.7 h, each base run ~4 h on dev80. Exp 1 + 1b: 5 runs, ~19 h. All dev runs (~13): ~50 h
with 1 worker, ~17 h with 3 workers (`--num_workers 3` with 3 API keys).
