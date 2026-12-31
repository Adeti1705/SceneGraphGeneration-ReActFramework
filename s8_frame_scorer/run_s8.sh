#!/usr/bin/env bash
# S8 frame scorer: every step on the GPU server (research2). Plan: s8_frame_scorer/README.md.
#
#   bash s8_frame_scorer/run_s8.sh gpus            # which of $GPUS are free right now (others' jobs are never touched)
#   bash s8_frame_scorer/run_s8.sh test            # end-to-end test on fake videos (CPU, 1 min)
#   bash s8_frame_scorer/run_s8.sh splits dedup freeze labels   # roles, near-duplicates, FREEZE (before any tuning), labels
#   bash s8_frame_scorer/run_s8.sh phase0          # quick first check on PVSG only (1 GPU, ~1-2 h)
#   bash s8_frame_scorer/run_s8.sh features        # all features, one shard per free GPU, in the background
#   bash s8_frame_scorer/run_s8.sh status          # progress of the feature shards
#   bash s8_frame_scorer/run_s8.sh train           # staged training: weights at 50% and 100% of each dataset
#   bash s8_frame_scorer/run_s8.sh checks          # what the model learns (shuffled labels, ablations, ...)
#   bash s8_frame_scorer/run_s8.sh transfer        # cross-dataset generalisation: train on one / all but one, judge on each
#   bash s8_frame_scorer/run_s8.sh evaluate        # offline photo tests on the TUNING videos
#   bash s8_frame_scorer/run_s8.sh export          # score files for Aditi (tuning + test videos)
#   bash s8_frame_scorer/run_s8.sh test_eval       # ONCE, at the very end: the same tests on the test videos
#
# Paths (change them here or set them before the command):
#   WORK  everything we write          DATA  the downloaded datasets      PVSG  Aditi's datasets folder
#   GPUS  the GPUs we may use (default: the free RTX 2080 Ti cards 1 3 4 6)
set -euo pipefail
cd "$(dirname "$0")/.."

WORK=${WORK:-/media/nas_mount/kanupriya/s8_out}
DATA=${DATA:-/media/nas_mount/kanupriya/data}
PVSG=${PVSG:-/media/nas_mount/kanupriya/datasets}          # with "PVSG dataset.json" and vidor/ epic_kitchen/ ego4d/
PVSG_JSON=${PVSG_JSON:-$PVSG/PVSG dataset.json}
DEV80=${DEV80:-tools/harness/dev80_videos.json}
GPUS=${GPUS:-1 3 4 6}
PY=${PY:-python}
STAGES=${STAGES:-vidor:50,vidor:100,pvsg:50,pvsg:100,epic:50,epic:100,vidvrd:50,vidvrd:100}
export HF_HOME=${HF_HOME:-/media/nas_mount/kanupriya/hf_cache}       # model downloads stay in our folder
export TORCH_HOME=${TORCH_HOME:-/media/nas_mount/kanupriya/torch_cache}

ROOTS=(--root "pvsg=$PVSG" --root "vidor=$DATA/vidor/video" --root "vidvrd=$DATA/vidvrd/videos"
       --root "epic=$DATA/EPIC-KITCHENS" --root "svg2=$DATA/svg2/videos" --root "svg2test=$DATA/svg2test/videos")
LABEL_SRC=(--pvsg_json "$PVSG_JSON" --vidor_ann "$DATA/vidor/annotation" --vidvrd_ann "$DATA/vidvrd/annotations"
           --epic_dir "$DATA/epic-kitchens-100-annotations")
[[ -f "$DATA/svg2/labels.jsonl" ]] && LABEL_SRC+=(--svg2_labels "$DATA/svg2/labels.jsonl")
if [[ -f "$DATA/svg2test/svg2test_gt.json" ]]; then LABEL_SRC+=(--svg2test_labels "$DATA/svg2test/svg2test_gt.json")   # Aditi's file
elif [[ -f "$DATA/svg2test/labels.jsonl" ]]; then LABEL_SRC+=(--svg2test_labels "$DATA/svg2test/labels.jsonl"); fi
MAN=$WORK/splits/manifest_final.csv
FROZEN=$WORK/splits/frozen.json
FZ=(--frozen "$FROZEN")
mkdir -p "$WORK/logs"
need_frozen() { [[ -f "$FROZEN" ]] || { echo "freeze the split first: bash s8_frame_scorer/run_s8.sh freeze"; exit 1; }; }

free_gpus() {  # the GPUs of $GPUS with < 1 GB used and no process: never share a card with someone's job
  local g used procs out=()
  for g in $GPUS; do
    used=$(nvidia-smi -i "$g" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
    procs=$(nvidia-smi -i "$g" --query-compute-apps=pid --format=csv,noheader | grep -c . || true)
    if [[ "$used" -lt 1000 && "$procs" -eq 0 ]]; then out+=("$g"); else echo "GPU $g busy ($used MiB, $procs processes): not used" >&2; fi
  done
  echo "${out[@]:-}"
}

final_stage() { ls -d "$WORK"/models/stage_* 2>/dev/null | sort | tail -1; }

for step in "$@"; do
  case "$step" in
    list) sed -n '2,20p' "$0" ;;
    gpus) echo "free: $(free_gpus)" ;;
    test) "$PY" s8_frame_scorer/tests/test_splits.py && "$PY" s8_frame_scorer/tests/test_s8.py ;;
    splits)
      a=(--pvsg_json "$PVSG_JSON" --dev80 "$DEV80" --out "$WORK/splits")
      [[ -d "$DATA/vidor/annotation" ]] && a+=(--vidor_ann "$DATA/vidor/annotation")
      [[ -d "$DATA/vidvrd/annotations" ]] && a+=(--vidvrd_ann "$DATA/vidvrd/annotations")
      [[ -d "$DATA/epic-kitchens-100-annotations" ]] && a+=(--epic_dir "$DATA/epic-kitchens-100-annotations")
      [[ -f "$DATA/svg2/train_index.csv" ]] && a+=(--svg2_index "$DATA/svg2/train_index.csv")
      [[ -f "$DATA/svg2test/svg2test_ids.csv" ]] && a+=(--svg2test "$DATA/svg2test/svg2test_ids.csv")
      "$PY" s8_frame_scorer/build_splits.py "${a[@]}" ;;
    dedup)
      g=$(free_gpus | awk '{print $1}'); [[ -n "$g" ]] || { echo "no free GPU"; exit 1; }
      CUDA_VISIBLE_DEVICES=$g "$PY" s8_frame_scorer/dedup.py --manifest "$WORK/splits/manifest.csv" "${ROOTS[@]}" \
        --cache "$WORK/dedup_cache" ;;
    freeze)
      "$PY" s8_frame_scorer/freeze.py --splits "$WORK/splits" ;;
    labels)
      need_frozen
      "$PY" s8_frame_scorer/labels.py --manifest "$MAN" "${LABEL_SRC[@]}" --out "$WORK/labels.jsonl" "${FZ[@]}" ;;
    phase0)
      need_frozen
      # PVSG only: features of its 400 videos on one GPU, one stage, tested on dev80
      g=$(free_gpus | awk '{print $1}'); [[ -n "$g" ]] || { echo "no free GPU"; exit 1; }
      CUDA_VISIBLE_DEVICES=$g "$PY" s8_frame_scorer/features.py --manifest "$MAN" "${ROOTS[@]}" --datasets pvsg \
        --object_words "$PVSG_JSON" --out "$WORK/features" 2>&1 | tee "$WORK/logs/phase0_features.log"
      CUDA_VISIBLE_DEVICES=$g "$PY" s8_frame_scorer/train.py "${FZ[@]}" --labels "$WORK/labels.jsonl" --features "$WORK/features" \
        --out "$WORK/models_phase0" --stages pvsg:50,pvsg:100
      CUDA_VISIBLE_DEVICES=$g "$PY" s8_frame_scorer/train.py "${FZ[@]}" --labels "$WORK/labels.jsonl" --features "$WORK/features" \
        --out "$WORK/models_phase0" --stages pvsg:100 --variant shuffled
      CUDA_VISIBLE_DEVICES=$g "$PY" s8_frame_scorer/train.py "${FZ[@]}" --labels "$WORK/labels.jsonl" --features "$WORK/features" \
        --out "$WORK/models_phase0" --stages pvsg:100 --variant position_only
      CUDA_VISIBLE_DEVICES=$g "$PY" s8_frame_scorer/evaluate.py "${FZ[@]}" --labels "$WORK/labels.jsonl" --features "$WORK/features" \
        --datasets pvsg --role tune --out "$WORK/eval_phase0" \
        --model "pvsg100=$WORK/models_phase0/stage_02_pvsg100/model.pt" \
        --model "shuffled=$WORK/models_phase0/shuffled/stage_01_pvsg100/model.pt" \
        --model "position_only=$WORK/models_phase0/position_only/stage_01_pvsg100/model.pt" ;;
    features)
      need_frozen
      read -r -a free <<< "$(free_gpus)"
      n=${#free[@]}; [[ $n -gt 0 ]] || { echo "no free GPU"; exit 1; }
      echo "starting $n shards on GPUs ${free[*]} (logs: $WORK/logs/features_<i>.log)"
      for i in $(seq 0 $((n - 1))); do
        CUDA_VISIBLE_DEVICES=${free[$i]} nohup "$PY" s8_frame_scorer/features.py --manifest "$MAN" "${ROOTS[@]}" \
          --object_words "$PVSG_JSON" --out "$WORK/features" --shard "$i" --num_shards "$n" \
          > "$WORK/logs/features_$i.log" 2>&1 &
        echo "  shard $i on GPU ${free[$i]}: pid $!"
      done
      echo "re-run 'features' after a stop with the SAME number of free GPUs, so the shards stay the same" ;;
    status)
      for f in "$WORK"/logs/features_*.log; do echo "== $f"; tail -n 2 "$f"; done
      echo "feature files: $(find "$WORK/features" -name '*.npz' ! -name '*.tmp.npz' | wc -l)"
      cat "$WORK"/features/errors_shard*.txt 2>/dev/null | tail -n 5 || true ;;
    train)
      need_frozen
      g=$(free_gpus | awk '{print $1}'); [[ -n "$g" ]] || { echo "no free GPU"; exit 1; }
      CUDA_VISIBLE_DEVICES=$g "$PY" s8_frame_scorer/train.py "${FZ[@]}" --labels "$WORK/labels.jsonl" --features "$WORK/features" \
        --out "$WORK/models" --stages "$STAGES" 2>&1 | tee "$WORK/logs/train.log" ;;
    checks)
      # on the data of the last stage: L2 shuffled, L1 position only, L4 one feature group out, L5 one dataset out
      g=$(free_gpus | awk '{print $1}'); [[ -n "$g" ]] || { echo "no free GPU"; exit 1; }
      last=$(basename "$(final_stage)"); last=${last#stage_??_}
      need_frozen
      for v in shuffled position_only drop_A drop_B drop_C drop_D without_vidor without_pvsg without_epic without_vidvrd; do
        CUDA_VISIBLE_DEVICES=$g "$PY" s8_frame_scorer/train.py "${FZ[@]}" --labels "$WORK/labels.jsonl" --features "$WORK/features" \
          --out "$WORK/models" --stages "$STAGES" --only_stage "$last" --variant "$v" 2>&1 | tee "$WORK/logs/check_$v.log"
      done
      m=(--model "full=$(final_stage)/model.pt")
      for v in shuffled position_only drop_A drop_B drop_C drop_D without_vidor without_pvsg without_epic without_vidvrd; do
        f=$(ls "$WORK/models/$v"/stage_*/model.pt 2>/dev/null | tail -1); [[ -n "$f" ]] && m+=(--model "$v=$f")
      done
      CUDA_VISIBLE_DEVICES=$g "$PY" s8_frame_scorer/evaluate.py "${FZ[@]}" --labels "$WORK/labels.jsonl" --features "$WORK/features" \
        --role tune --budgets 8,16 --out "$WORK/eval_checks" "${m[@]}" ;;
    transfer)
      # cross-dataset generalisation: each dataset alone (only_X) and all but one (without_X), on the
      # data of the last stage; early stopping uses only the training datasets' tuning videos
      need_frozen
      g=$(free_gpus | awk '{print $1}'); [[ -n "$g" ]] || { echo "no free GPU"; exit 1; }
      last=$(basename "$(final_stage)"); last=${last#stage_??_}
      dsets=$(echo "$STAGES" | tr ',' '\n' | cut -d: -f1 | sort -u)
      m=(--model "all=$(final_stage)/model.pt")
      for d in $dsets; do
        for v in only_$d without_$d; do
          f=$(ls "$WORK/models/$v"/stage_*/model.pt 2>/dev/null | tail -1)
          if [[ -z "$f" ]]; then
            CUDA_VISIBLE_DEVICES=$g "$PY" s8_frame_scorer/train.py "${FZ[@]}" --labels "$WORK/labels.jsonl" --features "$WORK/features" \
              --out "$WORK/models" --stages "$STAGES" --only_stage "$last" --variant "$v" 2>&1 | tee "$WORK/logs/transfer_$v.log"
            f=$(ls "$WORK/models/$v"/stage_*/model.pt 2>/dev/null | tail -1)
          fi
          [[ -n "$f" ]] && m+=(--model "$v=$f")
        done
      done
      CUDA_VISIBLE_DEVICES=$g "$PY" s8_frame_scorer/evaluate.py "${FZ[@]}" --labels "$WORK/labels.jsonl" --features "$WORK/features" \
        --role tune --budgets 8,16 --out "$WORK/eval_transfer" "${m[@]}"
      echo "the matrix is at the end of $WORK/eval_transfer/eval.md" ;;
    evaluate)
      g=$(free_gpus | awk '{print $1}'); [[ -n "$g" ]] || { echo "no free GPU"; exit 1; }
      m=(); for d in "$WORK"/models/stage_*; do m+=(--model "$(basename "$d")=$d/model.pt"); done
      CUDA_VISIBLE_DEVICES=$g "$PY" s8_frame_scorer/evaluate.py "${FZ[@]}" --labels "$WORK/labels.jsonl" --features "$WORK/features" \
        --role tune --out "$WORK/eval_tune" "${m[@]}" ;;
    export)
      best=${BEST_STAGE:-$(final_stage)}
      "$PY" s8_frame_scorer/export_scores.py "${FZ[@]}" --model "$best/model.pt" --features "$WORK/features" \
        --labels "$WORK/labels.jsonl" --roles tune,test --out "$WORK/scores/$(basename "$best")"
      echo "send Aditi: $WORK/scores/$(basename "$best")  (S8_SCORES=<that folder> bash scripts/run_harness_v5.sh v5_s8)" ;;
    test_eval)
      best=${BEST_STAGE:?set BEST_STAGE to the chosen stage folder (chosen on the tuning videos)}
      "$PY" s8_frame_scorer/evaluate.py "${FZ[@]}" --labels "$WORK/labels.jsonl" --features "$WORK/features" \
        --role test --out "$WORK/eval_test" --model "chosen=$best/model.pt" ;;
    *) echo "unknown step: $step (try: list)"; exit 1 ;;
  esac
done
