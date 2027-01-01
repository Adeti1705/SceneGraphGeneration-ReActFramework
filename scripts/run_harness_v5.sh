#!/usr/bin/env bash
# Harness VERSION 5 runs: one command per experiment (plan: docs/HARNESS_V2_PLAN.md, part "Version 5").
# Folders: output/dev5 (PVSG dev80), output/tune5 (VidOR / VidVRD tuning 40), output/test5 (final, once).
# ref and ref2 (Aditi's agent) stay in output/dev.
#
#   bash scripts/run_harness_v5.sh list                       # show this help
#   bash scripts/run_harness_v5.sh setup                      # once: smoke test (no API calls)
#   bash scripts/run_harness_v5.sh v5_base ref_seen v5_noseen compare5_base     # Step A5: new base (1 agent run + 2 replays)
#   bash scripts/run_harness_v5.sh v5_s4                      # Step B5: S4 with the new rules
#   S7_SCORES=<folder> bash scripts/run_harness_v5.sh v5_s7   # Step B5: Aditi's S7 photo choice (score files)
#   bash scripts/run_harness_v5.sh v5_s7_scout                # Step B5: built-in change-peak photos (S7 start)
#   S8_SCORES=<folder> bash scripts/run_harness_v5.sh coverage5 v5_s8   # Step B5: S8 photo choice (score files)
#   bash scripts/run_harness_v5.sh v5_ov6 compare5_overview  # version 5 with the old 6-photo overview (fewer skims in v5_base?)
#   bash scripts/run_harness_v5.sh compare5_switches          # each switch vs v5_base
#   BEST_FLAGS="--focus_check 2" bash scripts/run_harness_v5.sh v5_best compare5_best   # Step C5
#   bash scripts/run_harness_v5.sh tune_vidor_ref tune_vidor_v5_base ...      # same names on VidOR tune40
#   bash scripts/run_harness_v5.sh tune_vidvrd_ref tune_vidvrd_v5_base ...    # and on VidVRD tune40
#   BEST_FLAGS="..." REF_VAL=<Aditi's scored val run> FROZEN=<S8 splits/frozen.json> bash scripts/run_harness_v5.sh test5   # Step D5, ONCE
#
# Version 7 (the informed agent; docs/HARNESS_RUNBOOK.md, part "Version 7"), on the fixed 40-video pilot list
# scripts/v7_pilot40.txt (20 VidOR, 10 EPIC, 10 Ego4D of dev80):
#   bash scripts/run_harness_v5.sh setup7                     # once: V7 tests (no API calls)
#   bash scripts/run_harness_v5.sh v7 compare7 report7        # run, compare with V5 and V1 on the same 40, write results/v7_pilot40
#   bash scripts/run_harness_v5.sh publish7                   # commit + push results/v7_pilot40 and the comparison tables
#   V7_SCORES=<S8 score folder> bash scripts/run_harness_v5.sh v7   # change map from S8 score files instead of the built-in scan
#   V7_MAX=24 bash scripts/run_harness_v5.sh v7               # if the model refuses 32 images in one call
#
# Settings you can change: WORKERS (parallel videos, 1 per API key), MODEL, JUDGE,
# JUDGE_KEYS (only checked by score_parallel.py; agy needs no real key), ALLOW_DIRTY=1,
# V5_ROOT (dataset root made by tools/harness/convert_to_pvsg_format.py, default ./datasets_v5).
set -euo pipefail
cd "$(dirname "$0")/.."

GT="./datasets/PVSG dev80.json"
GT_FULL="./datasets/PVSG dataset.json"
V5_ROOT=${V5_ROOT:-./datasets_v5}
OUT=output/dev
OUT5=output/dev5
OUT7=output/dev7
PILOT=scripts/v7_pilot40.txt
WORKERS=${WORKERS:-1}
MODEL=${MODEL:-agy/gemini-4-hydrogen-low}
JUDGE=${JUDGE:-agy/gemini-helium-low}
JUDGE_KEYS=${JUDGE_KEYS:-${NVIDIA_API_KEYS:-agy-needs-no-key}}
PY=${PY:-python}

AGENT=(--model_name "$MODEL" --pure_react --vocab_mode reference --max_steps 10 --num_workers "$WORKERS" --no_lenient_semantic)

# name -> agent flags. Each switch is tested ALONE on the version 5 base.
flags_for() {
  case "$1" in
    ref|ref2)     echo "" ;;                                     # Aditi's agent, no flags
    v5_base)      echo "--base_v5" ;;
    v5_s4)        echo "--base_v5 --focus_check 2" ;;
    v5_s7_scout)  echo "--base_v5 --frame_select scout" ;;
    v5_s7)        echo "--base_v5 --frame_select scores --frame_scores_dir ${S7_SCORES:?set S7_SCORES to the folder of S7 score files}" ;;
    v5_ov6)       echo "--base_v5 --overview_frames 6" ;;          # test: does the 8-photo overview make the planner skim less?
    v5_s8)        echo "--base_v5 --frame_select scores --frame_scores_dir ${S8_SCORES:?set S8_SCORES to the folder of S8 score files}" ;;
    v5_best)      echo "--base_v5 ${BEST_FLAGS:?set BEST_FLAGS to the switches that were KEPT}" ;;
    v7)           echo "--v7 --video_list scripts/v7_pilot40.txt ${V7_SCORES:+--frame_scores_dir $V7_SCORES} ${V7_MAX:+--v7_max_frames_per_look $V7_MAX}" ;;   # version 7 on the 40-video pilot
    v7_dev80)     echo "--v7 ${V7_SCORES:+--frame_scores_dir $V7_SCORES} ${V7_MAX:+--v7_max_frames_per_look $V7_MAX}" ;;                                       # version 7 on all of dev80
    *) return 1 ;;
  esac
}
NAMES="ref ref2 v5_base v5_ov6 v5_s4 v5_s7_scout v5_s7 v5_s8 v5_best v7 v7_dev80"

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

# $1 = name, $2 = output folder, $3 = dataset root, $4 = datasets, $5 = GT file, $6 = split
run_agent() {
  local name=$1 dir=$2 root=$3 dsets=$4 gt=$5 split=$6 flags
  flags=$(flags_for "$name")
  local agent=("${AGENT[@]}")
  [[ $dsets == svg2test ]] && agent=("${agent[@]/reference/none}")   # SVG2test: open vocabulary, never its own labels
  [[ -f "$dir/metrics_report.json" ]] && { echo "=== $name: $dir already scored, skipped"; return 0; }
  check_clean
  echo "=== $name -> $dir ($dsets $split): $flags"
  # shellcheck disable=SC2086
  "$PY" evaluate_pvsg_benchmark.py "${agent[@]}" --dataset_root "$root" --datasets "$dsets" --gt_file "$gt" \
    --split "$split" --output_dir "$dir" $flags
  score "$dir" "$gt"
}

replay() {  # $1 = source folder, $2 = new folder, $3 = GT file, $4 = on|off (exact, no calls)
  [[ -f "$1/metrics_report.json" ]] || { echo "run $1 first"; exit 1; }
  "$PY" -m tools.harness.replay_post --run "$1" --out "$2" --seen_check "$4" --force
  "$PY" report_metrics.py --pred_dir "$2" --gt_file "$3"
}

existing() { for d in "$@"; do [[ -f "$d/metrics_report.json" ]] && echo "$d"; done; return 0; }
compare() {  # $1 = out, $2 = reference, rest = runs
  local out=$1 ref=$2; shift 2
  local runs; runs=$(existing "$@")
  [[ -n "$runs" ]] || { echo "nothing to compare for $out yet"; return 0; }
  # shellcheck disable=SC2086
  "$PY" -m tools.harness.compare_runs --reference "$ref" --runs $runs --out "$out"
}

for step in "$@"; do
  case "$step" in
    list)  sed -n '2,30p' "$0" ;;
    setup) "$PY" -m tests.test_harness_smoke ;;
    setup7) "$PY" -m tests.test_v7 ;;
    v7)       run_agent v7 "$OUT7/v7" ./datasets vidor,epic_kitchen,ego4d "$GT" dev80 ;;
    v7_dev80) run_agent v7_dev80 "$OUT7/v7_dev80" ./datasets vidor,epic_kitchen,ego4d "$GT" dev80 ;;
    compare7)
      # version 7 against the version 5 base and against Aditi's agent, on the SAME 40 videos
      [[ -f "$OUT7/v7/metrics_report.json" ]] || { echo "run: bash scripts/run_harness_v5.sh v7"; exit 1; }
      "$PY" -m tools.harness.compare_runs --reference "$OUT5/base" --runs "$OUT7/v7" --videos "$PILOT" --out output/harness/compare7
      "$PY" -m tools.harness.compare_runs --reference "$OUT/ref" --runs $(existing "$OUT/ref2" "$OUT5/base" "$OUT7/v7") --videos "$PILOT" --out output/harness/compare7_vs_ref ;;
    report7)
      # every step of every video as readable files (steps.md) + the per-video logs, ready to commit
      "$PY" -m tools.v7.steps_report --run "$OUT7/v7" --ref "$OUT5/base" --videos "$PILOT" --compare output/harness/compare7 --out results/v7_pilot40 \
        --full_every 3 --full_also 1155_5810255954,1011_8212773822
      [[ -d output/harness/compare7_vs_ref ]] && cp output/harness/compare7_vs_ref/results.md results/v7_pilot40/compare_vs_aditi_ref.md
      [[ -d output/harness/compare7 ]] && cp output/harness/compare7/results.md results/v7_pilot40/compare_vs_v5_base.md
      true ;;
    publish7)
      # commit and push ONLY the results folder (the report refuses to write anything that looks like a key)
      [[ -f results/v7_pilot40/README.md ]] || { echo "run: bash scripts/run_harness_v5.sh report7"; exit 1; }
      git add results/v7_pilot40
      git commit -m "Version 7 pilot results: 40 dev80 videos, every step and notebook" || echo "(nothing new to commit)"
      git push origin HEAD ;;
    ref_seen)  replay "$OUT/ref" "$OUT5/ref_seen" "$GT" on ;;          # the check alone on Aditi's run
    v5_noseen) replay "$OUT5/base" "$OUT5/noseen" "$GT" off ;;         # v5 base without the check
    compare5_base)
      # ref2 vs ref = luck level; then the check alone, v5 without the check, v5 base
      compare output/harness/compare5_base "$OUT/ref" "$OUT/ref2" "$OUT5/ref_seen" "$OUT5/noseen" "$OUT5/base" ;;
    compare5_overview)
      compare output/harness/compare5_overview "$OUT/ref" "$OUT/ref2" "$OUT5/base" "$OUT5/ov6"
      compare output/harness/compare5_overview_vs_base "$OUT5/base" "$OUT5/ov6" ;;
    compare5_switches)
      compare output/harness/compare5_switches "$OUT5/base" "$OUT5/s4" "$OUT5/s7_scout" "$OUT5/s7" "$OUT5/s8" ;;
    compare5_best)
      compare output/harness/compare5_best "$OUT5/base" "$OUT5/best"
      compare output/harness/compare5_best_vs_ref "$OUT/ref" "$OUT5/base" "$OUT5/best" ;;
    coverage5)
      # offline: where the S8 (or S7) photos land on dev80, vs even photos. No calls.
      "$PY" -m tools.harness.coverage_check --dataset_root ./datasets --gt_file "$GT" --split dev80 \
        --frame_scores_dir "${S8_SCORES:-${S7_SCORES:?set S8_SCORES or S7_SCORES}}" --budgets 8,16,24 --out output/harness/coverage5 ;;
    tune_vidor_*|tune_vidvrd_*)
      ds=${step#tune_}; ds=${ds%%_*}; name=${step#tune_${ds}_}
      [[ " $NAMES " == *" $name "* ]] || { echo "unknown run name $name"; exit 1; }
      [[ -f "$V5_ROOT/${ds}_gt.json" ]] || { echo "make $V5_ROOT/${ds}_gt.json first (tools/harness/convert_to_pvsg_format.py)"; exit 1; }
      run_agent "$name" "output/tune5/$ds/${name#v5_}" "$V5_ROOT" "$ds" "$V5_ROOT/${ds}_gt.json" tune40 ;;
    compare_tune_vidor|compare_tune_vidvrd)
      ds=${step#compare_tune_}; d=output/tune5/$ds
      compare "output/harness/compare5_tune_$ds" "$d/ref" "$d/base" "$d/s4" "$d/s7_scout" "$d/s7" "$d/s8" "$d/best" ;;
    test5)
      # Step D5, ONCE, at the very end: the best version 5 on every final test set, against Aditi's agent.
      check_clean
      run_agent v5_best output/test5/pvsg/best ./datasets vidor,epic_kitchen,ego4d "$GT_FULL" val
      compare output/harness/compare5_test_pvsg "${REF_VAL:?set REF_VAL to the scored val run folder of Aditi}" output/test5/pvsg/best
      if [[ -n "${FROZEN:-}" ]]; then  # also on the clean PVSG val (no clip sharing an Ego4D recording with dev80)
        "$PY" -m tools.harness.compare_runs --reference "$REF_VAL" --runs output/test5/pvsg/best \
          --videos "$FROZEN:pvsg.test_clean" --out output/harness/compare5_test_pvsg_clean
      fi
      for ds in vidor vidvrd; do
        split=test; [[ $ds == vidor ]] && split=test200
        run_agent ref "output/test5/$ds/ref" "$V5_ROOT" "$ds" "$V5_ROOT/${ds}_gt.json" "$split"
        run_agent v5_best "output/test5/$ds/best" "$V5_ROOT" "$ds" "$V5_ROOT/${ds}_gt.json" "$split"
        compare "output/harness/compare5_test_$ds" "output/test5/$ds/ref" "output/test5/$ds/best"
      done
      if [[ -f ./datasets/svg2test_gt.json ]]; then  # SVG2test: open vocabulary; nothing was ever trained or tuned on it
        run_agent ref output/test5/svg2test/ref ./datasets svg2test ./datasets/svg2test_gt.json val
        run_agent v5_best output/test5/svg2test/best ./datasets svg2test ./datasets/svg2test_gt.json val
        compare output/harness/compare5_test_svg2test output/test5/svg2test/ref output/test5/svg2test/best
      else
        echo "no ./datasets/svg2test_gt.json: SVG2test skipped"
      fi ;;
    *)
      if [[ " $NAMES " == *" $step "* ]]; then
        dir=$OUT5/${step#v5_}; [[ $step == ref || $step == ref2 ]] && dir=$OUT/$step
        run_agent "$step" "$dir" ./datasets vidor,epic_kitchen,ego4d "$GT" dev80
      else echo "unknown step: $step (try: list)"; exit 1; fi ;;
  esac
done
