#!/bin/bash
#SBATCH --job-name=tlob_b0_eval
#SBATCH --account=YOUR_HPC_ACCOUNT
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=4:00:00
#SBATCH --output=/scratch/%u/tlob_logs/%x_%j.out
#SBATCH --error=/scratch/%u/tlob_logs/%x_%j.err

# Eval for Baseline 0. No GPU, so the three seeds can be submitted together
# after the matching train jobs finish:
#   sbatch --export=ALL,SEED=1 scripts/run_b0_eval.slurm
#   sbatch --export=ALL,SEED=2 scripts/run_b0_eval.slurm
#   sbatch --export=ALL,SEED=3 scripts/run_b0_eval.slurm
#
# Must pass the same NAME / seed / horizons as training so resolve_run_dir
# finds $TLOB_CKPT_DIR/TLOB/${NAME}/seed${SEED}/forecasts.
# Writes eval to .../${NAME}/seed${SEED}/eval/h10/
#
# After all three evals:
#   python scripts/aggregate_seeds.py --name B0

set -euo pipefail
cd "$(dirname "$0")/.."

source /scratch/$USER/venvs/tlob/bin/activate

export TLOB_DATA_DIR=/scratch/$USER/tlob_data
export TLOB_CKPT_DIR=/scratch/$USER/tlob_checkpoints
export TMPDIR=/scratch/$USER/tmp

mkdir -p /scratch/$USER/tlob_logs "$TMPDIR"

NAME="${NAME:-B0}"
SEED="${SEED:-1}"

echo "Node: $(hostname)  name=${NAME}  seed=${SEED}"

python main.py model=tlob dataset=btc \
  experiment.name="${NAME}" \
  experiment.mode=walkforward_eval \
  experiment.is_data_preprocessed=True \
  experiment.include_ofi=false \
  experiment.seed="${SEED}" \
  experiment.horizons="[10]" \
  experiment.len_smooth=1 \
  experiment.is_wandb=False \
  model.hyperparameters_fixed.use_dual_attention=false \
  hydra.job.chdir=False
