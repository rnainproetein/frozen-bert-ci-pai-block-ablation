#!/usr/bin/env bash
# Run the complete 5 x 7 x 3 matrix sequentially on one cloud GPU.
# Safe to rerun: train.py --skip_existing skips valid completed results.

set -u
set -o pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT" || exit 1

export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTHONUNBUFFERED=1

FEATURES=(S P R M F)
ABLATIONS=(Full No-L1-4 No-L5-8 No-L9-12 Only-L1-4 Only-L5-8 Only-L9-12)
SEEDS=(42 43 44)
OUTPUT_DIR="${OUTPUT_DIR:-$ROOT/results/cloud_runs}"
LOG_DIR="${LOG_DIR:-$ROOT/logs/cloud_runs}"
STATUS_FILE="${STATUS_FILE:-$ROOT/logs/cloud_overnight_status.tsv}"
EXPECTED_TOTAL=105

mkdir -p "$OUTPUT_DIR" "$LOG_DIR" "$(dirname "$STATUS_FILE")"
printf 'feature\tablation\tseed\tstatus\tfinished_at\tlog\n' > "$STATUS_FILE"

completed=0
failed=0
task_id=0

printf 'Cloud batch started at %s\n' "$(date -Is)"
printf 'Root: %s\nOutput: %s\nGPU: %s\n' "$ROOT" "$OUTPUT_DIR" "$CUDA_VISIBLE_DEVICES"

for seed in "${SEEDS[@]}"; do
  for feature in "${FEATURES[@]}"; do
    for ablation in "${ABLATIONS[@]}"; do
      task_id=$((task_id + 1))
      run_name="${feature}_${ablation}_seed${seed}"
      task_log="$LOG_DIR/${run_name}.log"

      printf '\n[%03d/%03d] START %s at %s\n' \
        "$task_id" "$EXPECTED_TOTAL" "$run_name" "$(date -Is)"

      if python -u scripts/train.py \
        --feature "$feature" \
        --ablation "$ablation" \
        --seed "$seed" \
        --model_path "$ROOT/bert-base-chinese" \
        --data_dir "$ROOT/data/processed" \
        --output_dir "$OUTPUT_DIR" \
        --max_length 384 \
        --num_workers "${NUM_WORKERS:-0}" \
        --require_cuda \
        --no_progress \
        --skip_existing 2>&1 | tee "$task_log"; then
        completed=$((completed + 1))
        printf '[%03d/%03d] OK %s\n' "$task_id" "$EXPECTED_TOTAL" "$run_name"
        printf '%s\t%s\t%s\tok\t%s\t%s\n' \
          "$feature" "$ablation" "$seed" "$(date -Is)" "$task_log" >> "$STATUS_FILE"
      else
        exit_code=$?
        failed=$((failed + 1))
        printf '[%03d/%03d] FAILED %s (exit=%s); continuing\n' \
          "$task_id" "$EXPECTED_TOTAL" "$run_name" "$exit_code"
        printf '%s\t%s\t%s\tfailed\t%s\t%s\n' \
          "$feature" "$ablation" "$seed" "$(date -Is)" "$task_log" >> "$STATUS_FILE"
      fi
    done
  done
done

shopt -s nullglob
result_files=("$OUTPUT_DIR"/*.json)
shopt -u nullglob

printf '\nCloud batch finished at %s\n' "$(date -Is)"
printf 'Tasks OK (including previously completed): %d\n' "$completed"
printf 'Tasks failed: %d\n' "$failed"
printf 'JSON files in output directory: %d (expected %d)\n' \
  "${#result_files[@]}" "$EXPECTED_TOTAL"
printf 'Status table: %s\n' "$STATUS_FILE"

if [ "$failed" -ne 0 ] || [ "${#result_files[@]}" -ne "$EXPECTED_TOTAL" ]; then
  printf 'Batch needs attention. Review failed logs, then rerun this script to resume.\n'
  exit 1
fi

printf 'All 105 runs are present. Check metrics and download the results before stopping the instance.\n'
