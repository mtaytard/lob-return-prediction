#!/bin/bash
#SBATCH --job-name=tlob_b0
#SBATCH --account=YOUR_HPC_ACCOUNT
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=/scratch/%u/tlob_logs/%x_%j.out
#SBATCH --error=/scratch/%u/tlob_logs/%x_%j.err

# Baseline 0: raw labels (len_smooth=1), single horizon 10, temporal-only
# attention, LOB-40 (no OFI), warm walk-forward, 30 min train / 1 min val,
# shared test 14 Feb 2026 09:30–16:00 UTC (390 folds).
#
# Requires a fresh preprocess first: scripts/preprocess_walkforward.slurm
#
# No Slurm array: this QOS hits QOSGrpGRES (1 GPU) and JobArrayTaskLimit.
# Submit ONE seed, wait until it is running/done, then the next:
#   mkdir -p /scratch/$USER/tlob_logs
#   sbatch --export=ALL,SEED=1 scripts/run_b0.slurm
#   sbatch --export=ALL,SEED=2 scripts/run_b0.slurm
#   sbatch --export=ALL,SEED=3 scripts/run_b0.slurm
#
# Smoke (~20 folds from 09:30 UTC):
#   sbatch --export=ALL,SEED=1,NAME=B0_smoke,FOLD_END=9199 scripts/run_b0.slurm
#
# Writes to $TLOB_CKPT_DIR/TLOB/${NAME}/seed${SEED}/

set -euo pipefail
cd "$(dirname "$0")/.."

source /scratch/$USER/venvs/tlob/bin/activate

export TLOB_DATA_DIR=/scratch/$USER/tlob_data
export TLOB_CKPT_DIR=/scratch/$USER/tlob_checkpoints
export TMPDIR=/scratch/$USER/tmp
export PIP_CACHE_DIR=/scratch/$USER/.pip-cache
export LIGHTNING_ROOT_DIR=/scratch/$USER/tlob_lightning
export HYDRA_OUTPUT=/scratch/$USER/tlob_hydra_outputs
export WANDB_DIR=/scratch/$USER/wandb
export WANDB_CACHE_DIR=/scratch/$USER/wandb_cache

mkdir -p /scratch/$USER/tlob_logs "$TLOB_CKPT_DIR" "$TMPDIR" \
         "$PIP_CACHE_DIR" "$LIGHTNING_ROOT_DIR" "$HYDRA_OUTPUT" \
         "$WANDB_DIR" "$WANDB_CACHE_DIR"

NAME="${NAME:-B0}"
SEED="${SEED:-1}"
FOLD_START="${FOLD_START:-9179}"
FOLD_END="${FOLD_END:-9569}"

echo "Node: $(hostname)  name=${NAME}  seed=${SEED}  folds=[${FOLD_START}, ${FOLD_END})"
nvidia-smi || true

python main.py model=tlob dataset=btc \
  dataset.dates="[2026-02-08, 2026-02-21]" \
  experiment.name="${NAME}" \
  experiment.mode=walkforward \
  experiment.is_data_preprocessed=True \
  experiment.include_ofi=false \
  experiment.seed="${SEED}" \
  experiment.horizons="[10]" \
  experiment.len_smooth=1 \
  experiment.fold_mode=warm \
  experiment.train_minutes=30 \
  experiment.val_minutes=1 \
  experiment.test_minutes=1 \
  experiment.step_minutes=1 \
  experiment.fold_start="${FOLD_START}" \
  experiment.fold_end="${FOLD_END}" \
  experiment.walkforward_max_epochs=3 \
  experiment.baseline_type=mean_return \
  experiment.is_wandb=True \
  model.hyperparameters_fixed.use_dual_attention=false \
  model.hyperparameters_fixed.hidden_dim=40 \
  hydra.job.chdir=False
