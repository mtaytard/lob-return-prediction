#!/usr/bin/env python3
"""Find the contiguous walk-forward fold window that maximizes oracle_sign_only_bps.

Oracle per fold (same definition as eval ``benchmark.vs_training_labels``):
    mean(|true_return_bp|) over valid test windows in that fold,
    i.e. the ceiling for a perfect-sign-only strategy on smoothed training labels.

Uses the same fold boundaries as ``run_walkforward.py`` (WalkForwardSplitter +
test label slicing + Dataset length cap). Only needs preprocessed walk-forward
artifacts on disk — no model checkpoints or forecast parquets required.

Typical local usage (only needs numpy + pandas; no PyTorch):

    cd paper7_test/TLOB
    python scripts/find_best_oracle_fold_window.py \\
      --data-dir ./local_btc \\
      --horizon 10 \\
      --window-folds 200 \\
      --train-minutes 60 --val-minutes 1 --test-minutes 1 --step-minutes 1 \\
      --pretrain-minutes 720

Download from cluster (minimum):
    scp user@login.torch.hpc.nyu.edu:/scratch/$USER/tlob_data/BTC/pct_change.npy ./local_btc/BTC/
    scp user@login.torch.hpc.nyu.edu:/scratch/$USER/tlob_data/BTC/ts.npy ./local_btc/BTC/

Optional (validate against an existing run's parquets):
    scp -r user@cluster:.../forecasts/ ./local_forecasts/
    python scripts/find_best_oracle_fold_window.py ... --forecast-dir ./local_forecasts --horizon 10
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Allow running as ``python scripts/find_best_oracle_fold_window.py`` from TLOB/.
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from preprocessing.walkforward import WalkForwardSplitter

# Inlined from constants.py / utils_data.py so this script runs without PyTorch.
HORIZONS = [2, 5, 10, 20, 50, 100, 200]
LEN_SMOOTH = 5
BP_SCALE = 10_000.0


def _label_window_offset(seq_size: int, len_smooth: int, horizon: int) -> int:
    return seq_size - min(len_smooth, horizon)


def _pct_change_to_bp(pct_change: np.ndarray) -> np.ndarray:
    return np.asarray(pct_change, dtype=np.float64) * BP_SCALE


def _dataset_valid_length(y: np.ndarray, n_rows: int, seq_size: int) -> int:
    """Match preprocessing.dataset.Dataset length cap (regression, 1-D y)."""
    max_start = max(0, n_rows - seq_size + 1)
    if y.size == 0:
        return 0
    invalid = np.isnan(y) if np.issubdtype(y.dtype, np.floating) else (y < 0)
    if invalid.ndim > 1:
        invalid = invalid.any(axis=tuple(range(1, invalid.ndim)))
    first_sentinel = int(np.where(invalid)[0].min()) if invalid.any() else y.shape[0]
    return min(first_sentinel, max_start, y.shape[0])


def _label_offset(seq_size: int, horizons: list[int]) -> int:
    offsets = {_label_window_offset(seq_size, LEN_SMOOTH, h) for h in horizons}
    if len(offsets) != 1:
        raise ValueError(
            f"Horizons {horizons} have mixed label offsets {offsets}; "
            f"pass a single horizon or a set with the same offset."
        )
    return offsets.pop()


def _oracle_from_forecast_parquets(forecast_dir: Path, horizon: int) -> pd.DataFrame:
    """Oracle per fold from saved walk-forward parquets (ground-truth check)."""
    paths = sorted(forecast_dir.glob("fold_*.parquet"))
    paths = [p for p in paths if not p.name.endswith("_baseline.parquet")]
    rows = []
    for path in paths:
        fold_idx = int(path.stem.split("_")[1])
        df = pd.read_parquet(path)
        true_col = f"true_return_bp_h{horizon}"
        if true_col not in df.columns:
            if "true_return_bp" not in df.columns:
                raise KeyError(f"{path}: no {true_col!r} or legacy true_return_bp")
            y = df["true_return_bp"].to_numpy(dtype=np.float64)
        else:
            y = df[true_col].to_numpy(dtype=np.float64)
        oracle = float(np.mean(np.abs(y[np.isfinite(y)])))
        rows.append({
            "fold_idx": fold_idx,
            "oracle_sign_only_bp": oracle,
            "n_test_samples": int(np.isfinite(y).sum()),
            "source": "parquet",
        })
    return pd.DataFrame(rows).sort_values("fold_idx").reset_index(drop=True)


def _oracle_per_fold_from_artifacts(
    *,
    pct_change: np.ndarray,
    ts: np.ndarray,
    horizon: int,
    seq_size: int,
    train_minutes: float,
    val_minutes: float,
    test_minutes: float,
    step_minutes: float,
    pretrain_minutes: float,
) -> pd.DataFrame:
    """Recompute oracle per fold from pct_change.npy + ts.npy."""
    if horizon not in HORIZONS:
        raise ValueError(f"horizon {horizon} not in HORIZONS={HORIZONS}")
    h_idx = HORIZONS.index(horizon)
    label_offset = _label_offset(seq_size, [horizon])

    splitter = WalkForwardSplitter(
        ts=ts,
        train_seconds=train_minutes * 60.0,
        val_seconds=val_minutes * 60.0,
        test_seconds=test_minutes * 60.0,
        step_seconds=step_minutes * 60.0,
        min_train_rows=seq_size + horizon + 1,
        min_test_rows=seq_size + horizon + 1,
    )

    pretrain_cutoff_ts: int | None = None
    if pretrain_minutes > 0:
        pretrain_cutoff_ts = int(ts[0]) + int(pretrain_minutes * 60.0 * 1e9)

    rows = []
    for fold in splitter:
        if pretrain_cutoff_ts is not None and fold.val_end_ts < pretrain_cutoff_ts:
            continue

        pct_slice = pct_change[fold.train_start:fold.test_end, h_idx]
        returns_bp = _pct_change_to_bp(pct_slice)
        returns_bp[~np.isfinite(pct_slice)] = np.nan

        n_train = fold.n_train
        n_val = fold.n_val
        n_test = fold.n_test
        test_returns_bp = returns_bp[
            n_train + n_val + label_offset : n_train + n_val + n_test
        ]

        valid_len = _dataset_valid_length(test_returns_bp, n_test, seq_size)
        if valid_len == 0:
            oracle_bp = float("nan")
            n_samples = 0
        else:
            y = test_returns_bp[:valid_len].astype(np.float64)
            oracle_bp = float(np.mean(np.abs(y[np.isfinite(y)])))
            n_samples = int(valid_len)

        rows.append({
            "fold_idx": int(fold.idx),
            "oracle_sign_only_bp": oracle_bp,
            "n_test_samples": n_samples,
            "train_start_ts": int(fold.train_start_ts),
            "test_end_ts": int(fold.test_end_ts),
            "source": "pct_change",
        })

    return pd.DataFrame(rows).sort_values("fold_idx").reset_index(drop=True)


def _best_contiguous_window(
    oracle_by_fold: pd.DataFrame,
    window_folds: int,
    *,
    min_samples_per_fold: int = 1,
) -> dict:
    """Sliding window over fold_idx order; maximize mean oracle_sign_only_bp."""
    df = oracle_by_fold.dropna(subset=["oracle_sign_only_bp"]).copy()
    df = df[df["n_test_samples"] >= min_samples_per_fold].reset_index(drop=True)
    if df.empty:
        raise RuntimeError("No folds with finite oracle values.")
    if len(df) < window_folds:
        raise RuntimeError(
            f"Only {len(df)} folds with oracle values; need window_folds={window_folds}."
        )

    values = df["oracle_sign_only_bp"].to_numpy(dtype=np.float64)
    fold_ids = df["fold_idx"].to_numpy(dtype=np.int64)

    best_start = 0
    best_sum = -np.inf
    window_sum = float(np.sum(values[:window_folds]))
    best_sum = window_sum

    for start in range(1, len(values) - window_folds + 1):
        window_sum += values[start + window_folds - 1] - values[start - 1]
        if window_sum > best_sum:
            best_sum = window_sum
            best_start = start

    end = best_start + window_folds
    chosen = df.iloc[best_start:end]
    return {
        "window_folds": int(window_folds),
        "rank_start": int(best_start),
        "rank_end_exclusive": int(end),
        "fold_idx_start": int(chosen["fold_idx"].iloc[0]),
        "fold_idx_end_inclusive": int(chosen["fold_idx"].iloc[-1]),
        "mean_oracle_sign_only_bp": float(chosen["oracle_sign_only_bp"].mean()),
        "sum_oracle_sign_only_bp": float(chosen["oracle_sign_only_bp"].sum()),
        "total_test_samples": int(chosen["n_test_samples"].sum()),
        "fold_idxs": chosen["fold_idx"].astype(int).tolist(),
    }


def _maybe_plot(oracle_by_fold: pd.DataFrame, best: dict, out_path: Path, horizon: int) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skipping plot.")
        return

    fig, ax = plt.subplots(figsize=(14, 4))
    ax.plot(
        oracle_by_fold["fold_idx"],
        oracle_by_fold["oracle_sign_only_bp"],
        linewidth=0.8,
        alpha=0.7,
        label="oracle per fold",
    )
    lo, hi = best["fold_idx_start"], best["fold_idx_end_inclusive"]
    mask = (oracle_by_fold["fold_idx"] >= lo) & (oracle_by_fold["fold_idx"] <= hi)
    ax.scatter(
        oracle_by_fold.loc[mask, "fold_idx"],
        oracle_by_fold.loc[mask, "oracle_sign_only_bp"],
        s=12,
        color="C3",
        label=f"best {best['window_folds']}-fold window",
        zorder=3,
    )
    ax.set_xlabel("fold idx")
    ax.set_ylabel("oracle_sign_only_bp (mean |y|)")
    ax.set_title(f"Oracle by fold (h={horizon}); best window mean={best['mean_oracle_sign_only_bp']:.4f} bp")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote plot: {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Find contiguous N-fold window maximizing oracle_sign_only_bps."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data") / "BTC",
        help="Directory containing pct_change.npy and ts.npy (default: DATA_DIR/BTC)",
    )
    parser.add_argument("--horizon", type=int, default=10, help="Label horizon (LOB events)")
    parser.add_argument("--seq-size", type=int, default=128)
    parser.add_argument("--window-folds", type=int, default=200)
    parser.add_argument("--train-minutes", type=float, default=60.0)
    parser.add_argument("--val-minutes", type=float, default=1.0)
    parser.add_argument("--test-minutes", type=float, default=1.0)
    parser.add_argument("--step-minutes", type=float, default=1.0)
    parser.add_argument(
        "--pretrain-minutes",
        type=float,
        default=0.0,
        help="Skip folds whose val window ends before this leading window (warm_pretrain).",
    )
    parser.add_argument(
        "--forecast-dir",
        type=Path,
        default=None,
        help="Optional: compare against oracle from saved fold_*.parquet files.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("oracle_fold_search"),
        help="Write per_fold_oracle.csv, best_window.json, optional plot here.",
    )
    args = parser.parse_args()

    data_dir = args.data_dir
    pct_path = data_dir / "pct_change.npy"
    ts_path = data_dir / "ts.npy"
    if not pct_path.is_file() or not ts_path.is_file():
        raise FileNotFoundError(
            f"Expected {pct_path} and {ts_path}. Download from cluster — see script docstring."
        )

    pct_change = np.load(pct_path)
    ts = np.load(ts_path)
    print(f"Loaded pct_change {pct_change.shape}, ts {ts.shape}")

    oracle_df = _oracle_per_fold_from_artifacts(
        pct_change=pct_change,
        ts=ts,
        horizon=args.horizon,
        seq_size=args.seq_size,
        train_minutes=args.train_minutes,
        val_minutes=args.val_minutes,
        test_minutes=args.test_minutes,
        step_minutes=args.step_minutes,
        pretrain_minutes=args.pretrain_minutes,
    )
    print(f"Computed oracle for {len(oracle_df)} folds (after pretrain skip).")

    if args.forecast_dir is not None:
        parquet_df = _oracle_from_forecast_parquets(args.forecast_dir, args.horizon)
        merged = oracle_df.merge(
            parquet_df[["fold_idx", "oracle_sign_only_bp"]],
            on="fold_idx",
            how="inner",
            suffixes=("_recomputed", "_parquet"),
        )
        if not merged.empty:
            diff = merged["oracle_sign_only_bp_recomputed"] - merged["oracle_sign_only_bp_parquet"]
            print(
                f"Parquet check on {len(merged)} folds: "
                f"mean abs diff = {np.abs(diff).mean():.6f} bp, max = {np.abs(diff).max():.6f} bp"
            )

    best = _best_contiguous_window(oracle_df, args.window_folds)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    per_fold_path = args.out_dir / f"per_fold_oracle_h{args.horizon}.csv"
    oracle_df.to_csv(per_fold_path, index=False)

    best_path = args.out_dir / f"best_window_{args.window_folds}folds_h{args.horizon}.json"
    payload = {
        "horizon": args.horizon,
        "seq_size": args.seq_size,
        "walkforward": {
            "train_minutes": args.train_minutes,
            "val_minutes": args.val_minutes,
            "test_minutes": args.test_minutes,
            "step_minutes": args.step_minutes,
            "pretrain_minutes": args.pretrain_minutes,
        },
        "best_window": best,
        "slurm_hint": {
            "experiment.fold_start": best["fold_idx_start"],
            "experiment.fold_end": best["fold_idx_end_inclusive"] + 1,
        },
    }
    with open(best_path, "w") as f:
        json.dump(payload, f, indent=2)

    plot_path = args.out_dir / f"oracle_by_fold_h{args.horizon}.png"
    _maybe_plot(oracle_df, best, plot_path, args.horizon)

    print(f"\nBest {args.window_folds}-fold window (max mean oracle_sign_only_bp):")
    print(f"  fold_idx: {best['fold_idx_start']} .. {best['fold_idx_end_inclusive']} (inclusive)")
    print(f"  mean oracle: {best['mean_oracle_sign_only_bp']:.6f} bp")
    print(f"  total test samples: {best['total_test_samples']}")
    print(f"\nFor SLURM re-run:")
    print(f"  experiment.fold_start={best['fold_idx_start']}")
    print(f"  experiment.fold_end={best['fold_idx_end_inclusive'] + 1}")
    print(f"\nWrote:\n  {per_fold_path}\n  {best_path}\n  {plot_path}")


if __name__ == "__main__":
    main()
