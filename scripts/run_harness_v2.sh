#!/usr/bin/env bash
# Harness v2 on dev80: one command per experiment (plan: docs/HARNESS_V2_PLAN.md).
#
#   bash scripts/run_harness_v2.sh list                 # show the experiments
#   bash scripts/run_harness_v2.sh setup                # once: split file + smoke test (no API calls)
#   bash scripts/run_harness_v2.sh ref2 base            # Step A: noise run + new base (agent runs)
#   bash scripts/run_harness_v2.sh compare_base         # Step A: base vs ref (and ref2 vs ref = noise)
#   bash scripts/run_harness_v2.sh s1_static s2_spatial3          # Step B: offline replays, minutes, no calls
#   bash scripts/run_harness_v2.sh s3_guard s4_focus2 s5_rules s10_defs s6_anchored s9_factor2   # Step B: agent runs
#   bash scripts/run_harness_v2.sh stage0 s7_scout s8_learned     # Step B: frame selection
#   bash scripts/run_harness_v2.sh compare_switches     # Step B: each switch vs base
#   BEST_FLAGS="--static_prior --focus_check 2" bash scripts/run_harness_v2.sh best compare_best   # Step C
#   BEST_FLAGS="..." REF_VAL=output/<aditi val run> bash scripts/run_harness_v2.sh val           # Step D, once
#
# Settings you can change: WORKERS (parallel videos, 1 per API key), MODEL, JUDGE,
# JUDGE_KEYS (only checked by score_parallel.py; agy needs no real key), ALLOW_DIRTY=1.
set -euo pipefail
cd "$(dirname "$0")/.."

GT="./datasets/PVSG dev80.json"
GT_FULL="./datasets/PVSG dataset.json"
OUT=output/dev
WORKERS=${WORKERS:-1}
MODEL=${MODEL:-agy/gemini-4-hydrogen-low}
JUDGE=${JUDGE:-agy/gemini-helium-low}
JUDGE_KEYS=${JUDGE_KEYS:-${NVIDIA_API_KEYS:-agy-needs-no-key}}
PY=${PY:-python}

COMMON=(--dataset_root ./datasets --datasets vidor,epic_kitchen,ego4d --model_name "$MODEL"
        --pure_react --vocab_mode reference --max_steps 10 --num_workers "$WORKERS" --no_lenient_semantic)

# name -> agent flags (all switches are tested ALONE on the new base)
flags_for() {
  case "$1" in
    ref|ref2)    echo "" ;;                                         # Aditi's agent, no flags
    base)        echo "--base_v2" ;;                                # new base
    s3_guard)    echo "--base_v2 --answer_guard" ;;
    s4_focus2)   echo "--base_v2 --focus_check 2" ;;
    s5_rules)    echo "--base_v2 --output_rules" ;;
    s6_anchored) echo "--base_v2 --entity_anchored" ;;
    s7_scout)    echo "--base_v2 --frame_select scout" ;;
    s8_learned)  echo "--base_v2 --frame_select learned --frame_scorer output/harness/frame_scorer.json" ;;
    s9_factor2)  echo "--base_v2 --frame_sampling_factor 2" ;;
    s10_defs)    echo "--base_v2 --predicate_definitions" ;;
    best)        echo "--base_v2 ${BEST_FLAGS:?set BEST_FLAGS to the switches that were KEPT}" ;;
    *) return 1 ;;
  esac
}

AGENT_RUNS="ref ref2 base s3_guard s4_focus2 s5_rules s6_anchored s7_scout s8_learned s9_factor2 s10_defs best"

check_clean() {
  # Runs must be on a committed state, so run_info.json names the exact code (git_dirty: false).
  if [[ "${ALLOW_DIRTY:-0}" != 1 ]] && ! git diff --quiet HEAD -- .; then
    echo "Uncommitted changes in tracked files:"; git status --short --untracked-files=no
    echo "Commit them first (or ALLOW_DIRTY=1 for a test run)."; exit 1
  fi
}

score() {  # $1 = run folder, $2 = GT file
  "$PY" score_parallel.py --pred_dir "$1" --gt_file "$2" --judge_model_name "$JUDGE" --api_keys "$JUDGE_KEYS" --num_workers "$WORKERS"
  "$PY" report_metrics.py --pred_dir "$1" --gt_file "$2"
}

run_agent() {  # $1 = name
  local name=$1 flags
  flags=$(flags_for "$name")
  check_clean
  echo "=== $name: $flags"
  # shellcheck disable=SC2086
  "$PY" evaluate_pvsg_benchmark.py "${COMMON[@]}" --gt_file "$GT" --split dev80 --output_dir "$OUT/$name" $flags
  score "$OUT/$name" "$GT"
}

replay() {  # $1 = name, rest = replay flags (code-only rules on the base run: exact, no calls)
  local name=$1; shift
  [[ -f "$OUT/base/metrics_report.json" ]] || { echo "run 'base' first"; exit 1; }
  "$PY" -m tools.harness.replay_post --run "$OUT/base" --out "$OUT/$name" --gt_file "$GT" --force "$@"
  "$PY" report_metrics.py --pred_dir "$OUT/$name" --gt_file "$GT"
}

existing() { for n in "$@"; do [[ -f "$OUT/$n/metrics_report.json" ]] && echo "$OUT/$n"; done; return 0; }

for step in "$@"; do
  case "$step" in
    list)
      sed -n '2,16p' "$0" ;;
    setup)
      [[ -f "$GT" ]] || "$PY" -m tools.harness.make_split --gt_file "$GT_FULL" --out "$GT"
      "$PY" -m tests.test_harness_smoke ;;
    s1_static)   replay s1_static --static_prior ;;
    s2_spatial3) replay s2_spatial3 --spatial_evidence 3 ;;
    stage0)
      "$PY" -m tools.harness.train_frame_scorer --dataset_root ./datasets --gt_file "$GT_FULL" \
        --split train --exclude_run "$OUT/ref" --out output/harness/frame_scorer.json
      "$PY" -m tools.harness.coverage_check --dataset_root ./datasets --gt_file "$GT_FULL" \
        --split train --dev_run "$OUT/ref" --frame_scorer output/harness/frame_scorer.json \
        --budgets 8,16,24,32 --out output/harness/coverage ;;
    compare_base)
      # ref2 vs ref shows the run-to-run noise; base must beat ref by more than that.
      "$PY" -m tools.harness.compare_runs --reference "$OUT/ref" --runs $(existing ref2 base) --out output/harness/compare_base ;;
    compare_switches)
      "$PY" -m tools.harness.compare_runs --reference "$OUT/base" \
        --runs $(existing s1_static s2_spatial3 s3_guard s4_focus2 s5_rules s6_anchored s7_scout s8_learned s9_factor2 s10_defs) \
        --out output/harness/compare_switches ;;
    compare_best)
      "$PY" -m tools.harness.compare_runs --reference "$OUT/base" --runs $(existing best) --out output/harness/compare_best
      "$PY" -m tools.harness.compare_runs --reference "$OUT/ref" --runs $(existing base best) --out output/harness/compare_best_vs_ref ;;
    val)
      # Step D, ONCE: the best combination on the 62 val videos, against Aditi's val run.
      check_clean
      "$PY" evaluate_pvsg_benchmark.py "${COMMON[@]}" --gt_file "$GT_FULL" --split val \
        --output_dir output/val/best_v2 --base_v2 ${BEST_FLAGS:?set BEST_FLAGS}
      score output/val/best_v2 "$GT_FULL"
      "$PY" -m tools.harness.compare_runs --reference "${REF_VAL:?set REF_VAL to the scored val run folder of Aditi}" \
        --runs output/val/best_v2 --out output/harness/compare_val ;;
    *)
      if [[ " $AGENT_RUNS " == *" $step "* ]]; then run_agent "$step"; else echo "unknown step: $step (try: list)"; exit 1; fi ;;
  esac
done
