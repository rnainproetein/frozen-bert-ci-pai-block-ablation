#!/bin/bash
#SBATCH --job-name=ci_pilot
#SBATCH -p i64m1tga40u
#SBATCH --array=0-5%3
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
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

FEATURES=(M M M M S F)
ABLATIONS=(Full No-L1-4 No-L5-8 No-L9-12 Full Full)
TASK_ID=$SLURM_ARRAY_TASK_ID
FEAT=${FEATURES[$TASK_ID]}
ABL=${ABLATIONS[$TASK_ID]}

echo "pilot task=${TASK_ID} feature=${FEAT} ablation=${ABL} seed=42"

python -u scripts/train.py \
  --feature "$FEAT" \
  --ablation "$ABL" \
  --seed 42 \
  --model_path "${MODEL_PATH:-$SLURM_SUBMIT_DIR/bert-base-chinese}" \
  --data_dir "${DATA_DIR:-$SLURM_SUBMIT_DIR/data/processed}" \
  --output_dir "${OUTPUT_DIR:-$SLURM_SUBMIT_DIR/results/runs}" \
  --max_length 384 \
  --num_workers "${NUM_WORKERS:-2}" \
  --require_cuda \
  --no_progress \
  --skip_existing
