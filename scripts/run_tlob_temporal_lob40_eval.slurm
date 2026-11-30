#!/bin/bash
#SBATCH --job-name=tlob_eval_temporal_lob40
#SBATCH --account=YOUR_HPC_ACCOUNT
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=4:00:00
#SBATCH --output=/scratch/%u/tlob_logs/%x_%j.out
#SBATCH --error=/scratch/%u/tlob_logs/%x_%j.err

# Eval for temporal / LOB-40. No Slurm array (JobArrayTaskLimit on this QOS).
# No GPU, so the three seeds can be submitted together.
#   sbatch --export=ALL,SEED=1 scripts/run_tlob_temporal_lob40_eval.slurm
# Writes:
#   $TLOB_EVAL_DIR/eval_h{H}_reg_temporal_lob40_seed{SEED}/

set -euo pipefail
cd "$(dirname "$0")/.."

source /scratch/$USER/venvs/tlob/bin/activate

export TLOB_DATA_DIR=/scratch/$USER/tlob_data
export TLOB_CKPT_DIR=/scratch/$USER/tlob_checkpoints
export TLOB_EVAL_DIR=/scratch/$USER/tlob_eval
export TMPDIR=/scratch/$USER/tmp

mkdir -p /scratch/$USER/tlob_logs "$TLOB_EVAL_DIR" "$TMPDIR"

SEED="${SEED:-1}"

echo "Node: $(hostname)  seed=${SEED}"

python main.py model=tlob dataset=btc \
  experiment.mode=walkforward_eval \
  experiment.is_data_preprocessed=True \
  experiment.include_ofi=false \
  experiment.seed="${SEED}" \
  experiment.horizons="[2,5,10,20]" \
  experiment.is_wandb=False \
  model.hyperparameters_fixed.use_dual_attention=false \
  hydra.job.chdir=False
