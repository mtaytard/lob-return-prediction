#!/bin/bash
#SBATCH --job-name=tlob_preprocess
#SBATCH --account=YOUR_HPC_ACCOUNT
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=/scratch/%u/tlob_logs/%x_%j.out
#SBATCH --error=/scratch/%u/tlob_logs/%x_%j.err

# Rebuild walk-forward artifacts from Binance parquet (no GPU).
#
# Writes $TLOB_DATA_DIR/BTC/{full_raw,pct_change,ts}.npy. full_raw keeps a
# trailing OFI block; training drops it with experiment.include_ofi=false.
#
# The date range and the output directory are BOTH parameters, because the
# artifact filenames are fixed: two date ranges written to the same
# TLOB_DATA_DIR overwrite each other silently, and nothing downstream
# re-checks the dates (the span check below is the only guard).
#
# Final OOS window (default) — 14 days from 15 Feb, test day 21 Feb:
#   mkdir -p /scratch/$USER/tlob_logs
#   sbatch --export=ALL,WIPE=1 scripts/preprocess_walkforward.slurm
#
# Development window — rebuilds what B0..B4 ran on, in its own directory:
#   sbatch --export=ALL,WIPE=1,DATE_START=2026-02-08,DATE_END=2026-02-21,TLOB_DATA_DIR=/scratch/$USER/tlob_data scripts/preprocess_walkforward.slurm
#
# Override the parquet root if it is not /scratch/$USER/binance:
#   sbatch --export=ALL,WIPE=1,BINANCE_DIR=/path/to/binance scripts/...
#
# Do NOT delete the parquet source (BINANCE_DIR).

set -euo pipefail
cd "$(dirname "$0")/.."

source /scratch/$USER/venvs/tlob/bin/activate

# Date range to build, and where it lands. Defaults are the final OOS
# window; it gets its own directory so the development artifacts that
# B0..B4 were evaluated on stay reproducible.
DATE_START="${DATE_START:-2026-02-15}"
DATE_END="${DATE_END:-2026-03-01}"
export TLOB_DATA_DIR="${TLOB_DATA_DIR:-/scratch/$USER/tlob_data_oos}"

# First fold whose test window you intend to run, used only to print the
# wall-clock time it maps to. Must match experiment.fold_start.
FOLD_START="${FOLD_START:-9179}"
TRAIN_MINUTES="${TRAIN_MINUTES:-30}"
VAL_MINUTES="${VAL_MINUTES:-1}"

export TMPDIR=/scratch/$USER/tmp
export PIP_CACHE_DIR=/scratch/$USER/.pip-cache
export HYDRA_OUTPUT=/scratch/$USER/tlob_hydra_outputs

BINANCE_DIR="${BINANCE_DIR:-/scratch/$USER/binance}"
WIPE="${WIPE:-0}"

mkdir -p /scratch/$USER/tlob_logs "$TLOB_DATA_DIR" "$TMPDIR" \
         "$PIP_CACHE_DIR" "$HYDRA_OUTPUT"

echo "Node: $(hostname)"
echo "TLOB_DATA_DIR=${TLOB_DATA_DIR}"
echo "BINANCE_DIR=${BINANCE_DIR}"
echo "dates=[${DATE_START}, ${DATE_END}]"
echo "WIPE=${WIPE}"

if [[ "${WIPE}" == "1" ]]; then
  echo "Wiping previous BTC artifacts under ${TLOB_DATA_DIR}/BTC"
  rm -f "${TLOB_DATA_DIR}/BTC/full_raw.npy" \
        "${TLOB_DATA_DIR}/BTC/pct_change.npy" \
        "${TLOB_DATA_DIR}/BTC/ts.npy" \
        "${TLOB_DATA_DIR}/BTC/train.npy" \
        "${TLOB_DATA_DIR}/BTC/val.npy" \
        "${TLOB_DATA_DIR}/BTC/test.npy"
  # Daily-CSV cache is keyed by the date range (see _ensure_daily_csvs_dir).
  # A non-empty folder makes the builder skip the parquet rebuild entirely.
  rm -rf "${TLOB_DATA_DIR}/BTC/BTC_${DATE_START}_${DATE_END}"
fi

ls -ld "${BINANCE_DIR}/symbol=BTCUSDT" || {
  echo "ERROR: expected Hive layout ${BINANCE_DIR}/symbol=BTCUSDT/date=YYYY-MM-DD/part.parquet"
  exit 1
}

# Both endpoints must exist as partitions, otherwise the build silently
# produces a shorter span than requested.
for d in "${DATE_START}" "${DATE_END}"; do
  if [[ ! -d "${BINANCE_DIR}/symbol=BTCUSDT/date=${d}" ]]; then
    echo "ERROR: missing parquet partition date=${d} under ${BINANCE_DIR}/symbol=BTCUSDT"
    exit 1
  fi
done

python main.py model=tlob dataset=btc \
  dataset.dates="[${DATE_START}, ${DATE_END}]" \
  dataset.source=local_binance_parquet \
  dataset.local_binance_dir="${BINANCE_DIR}" \
  dataset.sampling_type=NONE \
  experiment.mode=walkforward \
  experiment.is_data_preprocessed=False \
  experiment.preprocess_only=True \
  experiment.is_wandb=False \
  hydra.job.chdir=False

DATE_START="${DATE_START}" FOLD_START="${FOLD_START}" \
TRAIN_MINUTES="${TRAIN_MINUTES}" VAL_MINUTES="${VAL_MINUTES}" python - <<'PY'
import os
import sys

import numpy as np
import pandas as pd

btc = os.path.join(os.environ["TLOB_DATA_DIR"], "BTC")
full_raw = np.load(os.path.join(btc, "full_raw.npy"), mmap_mode="r")
ts = np.load(os.path.join(btc, "ts.npy"))
t0 = pd.Timestamp(int(ts[0]))

print("=== sanity ===")
print(f"full_raw {full_raw.shape}  (expect 50 cols = 40 LOB + 10 OFI)")
print(f"ts       {ts.shape}  {t0} .. {pd.Timestamp(int(ts[-1]))}")

# Training reads these arrays by path and never re-checks dataset.dates,
# so a stale build would run a different calendar under the right name.
expected = pd.Timestamp(os.environ["DATE_START"])
if t0.date() != expected.date():
    print(f"ERROR: ts[0] is {t0.date()}, expected {expected.date()}. "
          f"Stale artifacts in {btc}; re-run with WIPE=1.")
    sys.exit(1)

warmup = float(os.environ["TRAIN_MINUTES"]) + float(os.environ["VAL_MINUTES"])
fold_start = int(os.environ["FOLD_START"])
test_start = t0 + pd.Timedelta(minutes=fold_start + warmup)
print(
    f"fold_start={fold_start} -> test window opens {test_start} UTC "
    f"(t0 + {fold_start} folds + {warmup:.0f} min warmup)"
)
print(f"  +1440 folds ends {test_start + pd.Timedelta(minutes=1440)} UTC")
print("Confirm this against the first 'Fold ....' line of the training log.")
PY
