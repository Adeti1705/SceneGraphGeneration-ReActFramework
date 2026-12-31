#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$HOME/.gemini/bin:$PATH"
export LITELLM_LOCAL_MODEL_COST_MAP=True
PY=${PY:-python}
DATA=${S7_DATA:-../videoseek/datasets}
GT="$DATA/PVSG dev80.json"
if [[ ! -f "$GT" && -f "datasets/PVSG dev80.json" ]]; then DATA=datasets; GT="$DATA/PVSG dev80.json"; fi
check() { "$PY" -m tools.s7.check "$DATA"; }
case "${1:-}" in
  prepare) "$PY" -m tools.s7.prepare "$DATA" ;;
  metadata|upload|submit|gpu|fetch)
    "$PY" -m tools.s7.cloud "$1" "$DATA"
    if [[ $1 == gpu || $1 == fetch ]]; then check; fi ;;
  check) check ;;
  dino8|uniform8)
    extra=()
    if [[ $1 == dino8 ]]; then check; extra=(--frame_scores_dir .s7/maps); fi
    command -v agy >/dev/null || { echo "Install/sign into agy first"; exit 1; }
    OUT="output/dev5/s7_$1"
    "$PY" evaluate_pvsg_benchmark.py --dataset_root "$DATA" --gt_file "$GT" \
      --datasets vidor,epic_kitchen,ego4d --split dev80 --model_name agy/gemini-4-hydrogen-low \
      --pure_react --vocab_mode reference --max_steps 10 --num_workers 1 --api_keys agy-local \
      --no_lenient_semantic --base_v5 --prompt_version v5 --frame_select "$1" \
      --output_dir "$OUT" ${extra[@]+"${extra[@]}"}
    "$PY" -c 'import pathlib,sys
if len(list(pathlib.Path(sys.argv[1]).glob("*/*/scenegraph_raw.json")))!=80: sys.exit("Incomplete predictions. Resume this command when ready.")' "$OUT"
    "$PY" score_parallel.py --pred_dir "$OUT" --gt_file "$GT" \
      --judge_model_name agy/gemini-helium-low --api_keys agy-local --num_workers 1
    "$PY" report_metrics.py --pred_dir "$OUT" --gt_file "$GT"
    "$PY" -c 'import json,sys
if not json.load(open(sys.argv[1])).get("lenient_complete"): sys.exit("Judge incomplete. Resume when quota resets.")' "$OUT/metrics_report.json"
    ;;
  compare) "$PY" -m tools.harness.compare_runs --reference output/dev5/s7_uniform8 \
      --runs output/dev5/s7_dino8 --out .s7/comparison ;;
  *) echo "Usage: bash scripts/s7_dev80.sh prepare|metadata|gpu|upload|submit|fetch|check|dino8|uniform8|compare"; exit 1 ;;
esac
