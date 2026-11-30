#!/bin/bash
#SBATCH --job-name=tlob_final_mids
#SBATCH --account=YOUR_HPC_ACCOUNT
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/%u/tlob_logs/%x_%j.out
#SBATCH --error=/scratch/%u/tlob_logs/%x_%j.err

# Check whether Final point-return mids match the book on disk.
# Login nodes kill this: full_raw.npy does not fit an interactive session.
#   mkdir -p /scratch/$USER/tlob_logs
#   sbatch --export=ALL,SEED=1 scripts/check_final_mids.slurm
# Writes:
#   /scratch/$USER/tlob_logs/final_mid_check_seed${SEED}.txt
#   /scratch/$USER/tlob_logs/final_mid_outliers_seed${SEED}.csv

set -euo pipefail
cd "$(dirname "$0")/.."

source /scratch/$USER/venvs/tlob/bin/activate

export TLOB_DATA_DIR=/scratch/$USER/tlob_data
export TLOB_CKPT_DIR=/scratch/$USER/tlob_checkpoints
export TMPDIR=/scratch/$USER/tmp

SEED="${SEED:-1}"
HORIZON="${HORIZON:-5}"
FORECAST_DIR="${FORECAST_DIR:-$TLOB_CKPT_DIR/TLOB/Final/seed${SEED}/forecasts}"
REPORT="/scratch/$USER/tlob_logs/final_mid_check_seed${SEED}.txt"
OUTLIERS="/scratch/$USER/tlob_logs/final_mid_outliers_seed${SEED}.csv"

mkdir -p /scratch/$USER/tlob_logs "$TMPDIR"

echo "Node: $(hostname)  seed=${SEED}"
echo "Forecasts: ${FORECAST_DIR}"
echo "Report:    ${REPORT}"

python - << PY
import glob
import numpy as np
import pandas as pd

forecast_dir = "${FORECAST_DIR}"
raw_path = "${TLOB_DATA_DIR}/BTC/full_raw.npy"
ts_path = "${TLOB_DATA_DIR}/BTC/ts.npy"
horizon = int("${HORIZON}")
report_path = "${REPORT}"
outliers_path = "${OUTLIERS}"

raw = np.load(raw_path, mmap_mode="r")
ts = np.load(ts_path, mmap_mode="r")
paths = sorted(
    p for p in glob.glob(f"{forecast_dir}/fold_*.parquet")
    if not p.endswith("_baseline.parquet")
)
if not paths:
    raise SystemExit(f"No fold parquets in {forecast_dir}")

df = pd.concat(
    [
        pd.read_parquet(p, columns=["fold_idx", "global_idx", "ts_ns", "mid_price"])
        for p in paths
    ],
    ignore_index=True,
)

g = df["global_idx"].to_numpy()
if g.max() + horizon >= raw.shape[0]:
    raise SystemExit(
        f"global_idx {g.max()} + horizon {horizon} is past full_raw length {raw.shape[0]}"
    )

mid_t = df["mid_price"].to_numpy(dtype=np.float64)
mid_now = (raw[g, 0] + raw[g, 2]) / 2.0
mid_h = (raw[g + horizon, 0] + raw[g + horizon, 2]) / 2.0
point_bp = (mid_h - mid_t) / mid_t * 1e4
rel = np.abs(mid_now - mid_t) / np.maximum(np.abs(mid_t), 1e-12)
abs_bp = np.abs(point_bp)

lines = []
def say(msg=""):
    print(msg)
    lines.append(msg)

say(f"forecast_dir {forecast_dir}")
say(f"full_raw {raw_path} shape {raw.shape}")
say(f"ts span {pd.to_datetime(ts[0])} .. {pd.to_datetime(ts[-1])}")
say(f"rows {len(df)}  folds {df['fold_idx'].nunique()}  fold {df['fold_idx'].min()}..{df['fold_idx'].max()}")
say(f"forecast ts {pd.to_datetime(df['ts_ns'].min())} .. {pd.to_datetime(df['ts_ns'].max())}")
say(
    "parquet mid vs current full_raw: "
    f"median rel {np.median(rel):.3e}  "
    f"frac>1e-4 {(rel > 1e-4).mean():.4f}  "
    f"frac>1e-2 {(rel > 1e-2).mean():.4f}"
)
say(
    "point |return| bp: "
    f"median {np.median(abs_bp):.4f}  "
    f"mean {abs_bp.mean():.4f}  "
    f"p99 {np.quantile(abs_bp, 0.99):.4f}  "
    f"max {abs_bp.max():.4f}"
)
say(
    "share of sum(|return|) from the worst 20 rows: "
    f"{np.sort(abs_bp)[-20:].sum() / abs_bp.sum():.4f}"
)

order = np.argsort(-abs_bp)[:30]
out = df.iloc[order].copy()
out["mid_now"] = mid_now[order]
out["mid_h"] = mid_h[order]
out["bid_t"] = np.asarray(raw[g[order], 0])
out["ask_t"] = np.asarray(raw[g[order], 2])
out["bid_h"] = np.asarray(raw[g[order] + horizon, 0])
out["ask_h"] = np.asarray(raw[g[order] + horizon, 2])
out["point_bp"] = point_bp[order]
out["rel_mid"] = rel[order]
out["ts"] = pd.to_datetime(out["ts_ns"])
cols = [
    "fold_idx", "ts", "global_idx", "mid_price", "mid_now", "mid_h",
    "bid_t", "ask_t", "bid_h", "ask_h", "point_bp", "rel_mid",
]
say("")
say(out[cols].to_string(index=False))
out[cols].to_csv(outliers_path, index=False)

with open(report_path, "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
say(f"wrote {report_path}")
say(f"wrote {outliers_path}")
PY
