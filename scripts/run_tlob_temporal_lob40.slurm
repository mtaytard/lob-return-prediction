#!/bin/bash
#SBATCH --job-name=tlob_wf_temporal_lob40
#SBATCH --account=YOUR_HPC_ACCOUNT
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=/scratch/%u/tlob_logs/%x_%j.out
#SBATCH --error=/scratch/%u/tlob_logs/%x_%j.err

# One-pager baseline: temporal-only attention, 40 LOB features (no OFI).
# No Slurm array: this QOS hits QOSGrpGRES (1 GPU) and JobArrayTaskLimit.
# Submit ONE seed, wait until it is running/done, then the next:
#   mkdir -p /scratch/$USER/tlob_logs
#   sbatch --export=ALL,SEED=1 scripts/run_tlob_temporal_lob40.slurm
# Does not overwrite older OFI runs (..._wf_reg_temporal/ without _lob40).
#
# Dual-attention follow-up: same script with
#   model.hyperparameters_fixed.use_dual_attention=true
# which writes to ..._wf_reg_lob40/ (no _temporal).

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

SEED="${SEED:-1}"

echo "Node: $(hostname)  seed=${SEED}"
nvidia-smi || true

python main.py model=tlob dataset=btc \
  dataset.dates="[2026-02-08, 2026-02-21]" \
  experiment.mode=walkforward \
  experiment.is_data_preprocessed=True \
  experiment.include_ofi=false \
  experiment.seed="${SEED}" \
  experiment.horizons="[2,5,10,20]" \
  experiment.fold_mode=warm_pretrain \
  experiment.pretrain_minutes=720 \
  experiment.pretrain_val_minutes=30 \
  experiment.pretrain_max_epochs=50 \
  experiment.train_minutes=60 \
  experiment.val_minutes=1 \
  experiment.test_minutes=1 \
  experiment.step_minutes=1 \
  experiment.fold_start=5069 \
  experiment.fold_end=5269 \
  experiment.walkforward_max_epochs=3 \
  experiment.baseline_type=mean_return \
  experiment.is_wandb=True \
  model.hyperparameters_fixed.use_dual_attention=false \
  model.hyperparameters_fixed.hidden_dim=40 \
  hydra.job.chdir=False
