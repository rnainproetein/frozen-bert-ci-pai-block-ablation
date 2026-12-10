#!/bin/bash
#SBATCH --job-name=ci_smoke
#SBATCH -p debug
#SBATCH --array=0-2%2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

# Configure these lines according to the school HPC documentation.
# module load cuda/...
# module load anaconda/...
# conda activate poembert-ablation

export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"

FEATURES=(S M F)
FEAT=${FEATURES[$SLURM_ARRAY_TASK_ID]}

python -u scripts/train.py \
  --feature "$FEAT" \
  --ablation Full \
  --seed 42 \
  --model_path "${MODEL_PATH:-$SLURM_SUBMIT_DIR/bert-base-chinese}" \
  --data_dir "${DATA_DIR:-$SLURM_SUBMIT_DIR/data/processed}" \
  --output_dir "${OUTPUT_DIR:-$SLURM_SUBMIT_DIR/results/smoke}" \
  --max_length 384 \
  --dry_run \
  --dry_run_samples 50 \
  --epochs 1 \
  --num_workers "${NUM_WORKERS:-2}" \
  --require_cuda \
  --no_progress \
  --skip_existing
