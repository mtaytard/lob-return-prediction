"""Regime tagging for walk-forward predictions.

Regimes are computed from the GLOBAL `full_raw.npy` array, indexed by
each prediction row's `global_idx` (= last tick of the input window,
i.e. the "decision time"). This means regime windows for fold k look at
ticks that physically precede the decision time, irrespective of which
fold those ticks belonged to during training. This is the only way to
have a regime tag whose definition does not silently change with the
walk-forward step size.

Supported default regimes (the "rich" option from sub-phase 2c design):

    vol_quartile     int   0..3
        Realised vol over the previous VOL_WINDOW=60 ticks of mid-price
        log-returns, quartile-binned over the WHOLE evaluated OOS
        pool. Quartile 0 = calmest, quartile 3 = most volatile.

    hour_of_day      int   0..23  (UTC)
        Floor of ts to the hour. Captures intra-day micro-structure.

    trend_regime     str   "up" | "flat" | "down"
        Sign of the 60-tick rolling slope (mid_t / mid_{t-60} - 1). The
        "flat" band is determined by a per-eval epsilon equal to half a
        standard deviation of the slope distribution.

    fold_position    str   "start" | "mid" | "end"
        Tercile of the row's position within its OWN fold's test window.
        Useful for catching "model degrades as the test window ages".

A user-provided regimes file (CSV or parquet) is supported on top. It
must contain a `global_idx` column plus one or more regime columns. The
loader does a left-join on global_idx; missing rows get NaN.
"""

from __future__ import annotations

import os
from typing import Optional

import numpy as np
import pandas as pd


VOL_WINDOW = 60         # ticks
SLOPE_WINDOW = 60       # ticks
FOLD_POSITION_BINS = 3  # start / mid / end


def _safe_log_returns(mid: np.ndarray) -> np.ndarray:
    """log(mid_t / mid_{t-1}) with a 0 at index 0."""
    out = np.zeros_like(mid, dtype=np.float64)
    safe = (mid[1:] > 0) & (mid[:-1] > 0)
    out[1:][safe] = np.log(mid[1:][safe] / mid[:-1][safe])
    return out


def _rolling_std(arr: np.ndarray, window: int) -> np.ndarray:
    """Right-aligned rolling std of length `window`. Returns NaN for
    the first `window-1` rows. Implemented with pandas for vectorisation."""
    return pd.Series(arr).rolling(window=window, min_periods=window).std().to_numpy()


def _rolling_slope(mid: np.ndarray, window: int) -> np.ndarray:
    """Per-row return mid_t / mid_{t-window} - 1. NaN for first `window` rows."""
    out = np.full_like(mid, np.nan, dtype=np.float64)
    if mid.size > window:
        prev = mid[:-window]
        cur = mid[window:]
        with np.errstate(invalid="ignore", divide="ignore"):
            ret = np.where(prev > 0, cur / prev - 1.0, np.nan)
        out[window:] = ret
    return out


def compute_default_regimes(
    df: pd.DataFrame,
    full_raw: np.ndarray,
    ts: np.ndarray,
) -> pd.DataFrame:
    """Append the four default regime columns to a copy of `df`.

    Parameters
    ----------
    df : DataFrame
        Master predictions DataFrame. Must contain `global_idx`,
        `fold_idx`. Order is preserved.
    full_raw : (N, 40) array
        The walk-forward `full_raw.npy` array; rows are ticks, cols are
        LOBSTER-ordered ask/vask/bid/vbid for 10 levels.
    ts : (N,) int64 array
        Per-tick UTC nanosecond timestamps from `ts.npy`.

    Returns
    -------
    DataFrame with four new columns appended:
        vol_quartile (int8), hour_of_day (int8),
        trend_regime (str), fold_position (str).
    """
    out = df.copy()

    # Mid-price series indexed by absolute tick number.
    mid_all = (full_raw[:, 0] + full_raw[:, 2]) / 2.0

    # --- vol_quartile ---------------------------------------------------
    # We want vol_t for the decision-time tick = global_idx. Compute a
    # full per-tick rolling-vol array once on the whole timeline, then
    # gather by global_idx. Single O(N) pass, no per-row Python loops.
    logret = _safe_log_returns(mid_all)
    vol_per_tick = _rolling_std(logret, VOL_WINDOW)

    g = out["global_idx"].to_numpy()
    # Out-of-range safety (shouldn't happen, but defensive).
    g = np.clip(g, 0, vol_per_tick.size - 1)
    row_vol = vol_per_tick[g]

    finite = np.isfinite(row_vol)
    if finite.any():
        q = np.quantile(row_vol[finite], [0.25, 0.5, 0.75])
        bins = np.full(row_vol.shape[0], -1, dtype=np.int8)
        bins[finite] = np.digitize(row_vol[finite], q).astype(np.int8)
        out["vol_quartile"] = bins
    else:
        out["vol_quartile"] = np.int8(-1)

    # --- hour_of_day ----------------------------------------------------
    out["hour_of_day"] = (
        pd.to_datetime(out["ts_ns"].to_numpy(), utc=True).hour.astype(np.int8)
    )

    # --- trend_regime ---------------------------------------------------
    slope_per_tick = _rolling_slope(mid_all, SLOPE_WINDOW)
    row_slope = slope_per_tick[g]
    finite_s = np.isfinite(row_slope)
    if finite_s.any():
        eps = 0.5 * float(np.nanstd(row_slope[finite_s]))
    else:
        eps = 0.0
    trend = np.full(row_slope.shape[0], "flat", dtype=object)
    trend[(row_slope > eps) & finite_s] = "up"
    trend[(row_slope < -eps) & finite_s] = "down"
    out["trend_regime"] = trend

    # --- fold_position --------------------------------------------------
    # Tercile within each fold's own test window. Use rank/group_size
    # rather than ts so it works regardless of irregular spacing.
    def _tercile(group: pd.Series) -> np.ndarray:
        n = group.size
        if n == 0:
            return np.array([], dtype=object)
        pos = np.arange(n) / max(n - 1, 1)  # 0..1
        labels = np.full(n, "mid", dtype=object)
        labels[pos < 1 / 3] = "start"
        labels[pos >= 2 / 3] = "end"
        return labels

    out["fold_position"] = (
        out.groupby("fold_idx", sort=False, group_keys=False)["global_idx"]
        .transform(lambda s: pd.Series(_tercile(s), index=s.index))
    )

    return out


def load_regimes_file(path: str) -> Optional[pd.DataFrame]:
    """Load a user-supplied regimes file. Format: CSV or parquet with
    a `global_idx` column plus one or more regime columns. Returns
    None if `path` is empty/None or the file does not exist."""
    if not path:
        return None
    if not os.path.exists(path):
        raise FileNotFoundError(f"regimes_file not found: {path}")
    if path.endswith(".parquet"):
        df = pd.read_parquet(path)
    elif path.endswith((".csv", ".tsv")):
        df = pd.read_csv(path, sep="\t" if path.endswith(".tsv") else ",")
    else:
        raise ValueError(
            f"regimes_file extension not recognised (need .parquet/.csv/.tsv): {path}"
        )
    if "global_idx" not in df.columns:
        raise ValueError(f"regimes_file missing required column 'global_idx': {path}")
    return df


def attach_regimes(
    df: pd.DataFrame,
    full_raw: np.ndarray,
    ts: np.ndarray,
    regimes_file: Optional[str] = None,
) -> pd.DataFrame:
    """High-level wrapper: defaults + optional custom file. Returns a
    new DataFrame; never mutates `df`. Custom columns take priority
    over defaults of the same name (so users can override e.g.
    `vol_quartile` with their own definition by including it in the
    file)."""
    out = compute_default_regimes(df, full_raw, ts)
    custom = load_regimes_file(regimes_file) if regimes_file else None
    if custom is None:
        return out

    # Drop default columns the user is overriding to avoid _x/_y suffixes.
    overlap = [c for c in custom.columns if c in out.columns and c != "global_idx"]
    if overlap:
        out = out.drop(columns=overlap)
    return out.merge(custom, on="global_idx", how="left")


def list_regime_columns(df: pd.DataFrame) -> list[str]:
    """Return the regime columns of `df` in a stable order suitable
    for iterating during aggregation. Defaults first, then any custom
    extras (alphabetical)."""
    defaults = ["vol_quartile", "hour_of_day", "trend_regime", "fold_position"]
    present_defaults = [c for c in defaults if c in df.columns]
    # All cols that are NOT base parquet columns and NOT eval-derived
    # helper columns count as "extra regime columns" provided by the
    # user via regimes_file.
    base_cols = {
        "fold_idx", "global_idx", "ts_ns", "true", "pred",
        "p_up", "p_stat", "p_down", "mid_price",
        "true_return_bp", "pred_return_bp",  # walk-forward regression parquets
        "mid_t_plus_h",  # added by run_walkforward_eval._attach_mid_t_plus_h
    }
    known = set(df.columns) - base_cols
    extras = sorted(known - set(present_defaults))
    return present_defaults + extras
