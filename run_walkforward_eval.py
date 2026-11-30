"""Walk-forward evaluation: classification + PnL metrics, with
per-fold and per-regime breakdowns, model vs baseline.

This is the Phase-2c sibling of run_walkforward.py. It is strictly
read-only — it does not load model weights, does not run any forward
passes, never touches the training pipeline. All inputs come from the
parquet/JSON artefacts written by run_walkforward.py during 2b.

Outputs (under <DIR_SAVED_MODEL>/TLOB/eval_h{horizon}/ by default;
override with experiment.eval_dir):
    metrics.json
        Compact human-readable summary: pooled model/baseline numbers,
        per-fold mean/std, per-regime breakdown.

    metrics_long.parquet
        Long-form rows of (segment_type, segment_value, side, metric,
        value). One row per (segment, side, metric). Useful for ad-hoc
        plotting in a notebook without re-running this script.

    eval_summary.png
        4-panel diagnostic: per-fold accuracy + macro-F1 timeseries,
        per-fold PnL realisation, per-regime macro-F1 bar chart,
        per-regime mean PnL bar chart. Baseline overlaid where useful.

Wiring: main.py dispatches `experiment.mode=walkforward_eval` to
`run_walkforward_eval(config)` defined here.
"""

from __future__ import annotations

import glob
import json
import os
import re
import time
from typing import Optional

import numpy as np
import pandas as pd

import constants as cst
from config.config import Config
from eval.metrics import (
    PNL_TRADE_NOTIONAL_USD,
    compute_all_metrics,
    compute_all_regression_metrics,
    compute_benchmark_metrics,
    compute_benchmark_metrics_point_returns,
    compute_directional_realization_vs_oracle,
    directional_realization_per_fold,
    is_regression_forecast_df,
    metrics_to_long_rows,
    metrics_to_long_rows_regression,
)
from eval.regimes import attach_regimes, list_regime_columns
from utils.run_manifest import read_run_manifest, resolve_run_dir


FOLD_PARQUET_RE = re.compile(r"fold_(\d{4})\.parquet$")
BASELINE_PARQUET_RE = re.compile(r"fold_(\d{4})_baseline\.parquet$")
META_JSON_RE = re.compile(r"fold_(\d{4})_meta\.json$")


def run_walkforward_eval(config: Config) -> None:
    """Top-level evaluation entry point. Called from main.py.

    Multi-horizon: the walk-forward run writes one set of per-horizon
    forecast columns (true_return_bp_h{H} / pred_return_bp_h{H}) into a
    single forecasts dir. This evaluator loops over the requested horizons,
    slices the matching columns into the generic single-horizon shape, and
    writes one ``eval_h{H}_reg/`` folder per horizon (reusing all the
    existing per-horizon metric/regime/PnL machinery unchanged).
    """
    horizons = _resolve_eval_horizons(config)
    seq_size = int(config.model.hyperparameters_fixed["seq_size"])
    dataset_name = config.dataset.type.value
    seed = int(config.experiment.seed)

    # --- Resolve forecast_dir ------------------------------------------
    base_run_dir = resolve_run_dir(
        config,
        dataset_name=dataset_name,
        seq_size=seq_size,
        horizons=horizons,
        seed=seed,
    )
    forecast_dir = config.experiment.forecast_dir or os.path.join(
        base_run_dir, "forecasts"
    )
    if not os.path.isdir(forecast_dir):
        raise FileNotFoundError(
            f"forecast_dir does not exist: {forecast_dir}\n"
            f"Eval must use the same experiment.name / seed / horizons as the "
            f"training run that produced the forecasts, or point at them "
            f"explicitly with experiment.forecast_dir=<path>."
        )
    print(f"Reading forecasts from: {forecast_dir}")

    manifest = read_run_manifest(base_run_dir)
    if manifest:
        print(f"Run manifest: {os.path.join(base_run_dir, 'run_config.json')}")

    # --- Load all fold parquets + metas (once) -------------------------
    model_df_all = _load_all_fold_parquets(forecast_dir, kind="model")
    baseline_df_all = _load_all_fold_parquets(forecast_dir, kind="baseline")
    meta_records = _load_meta_records(forecast_dir)
    if model_df_all.empty:
        raise RuntimeError(f"No fold_XXXX.parquet files found in {forecast_dir}")
    print(
        f"Loaded {model_df_all['fold_idx'].nunique()} folds, "
        f"{len(model_df_all)} model rows, {len(baseline_df_all)} baseline rows"
    )

    # --- Sanity: model & baseline parquets must share the row keying ---
    _assert_keys_aligned(model_df_all, baseline_df_all)

    # --- Discover which horizons are actually present -------------------
    present = _present_horizons(model_df_all)
    if present:
        missing = [h for h in horizons if h not in present]
        if missing:
            print(
                f"  WARNING: requested horizons {missing} not in forecast "
                f"columns {present}; evaluating {present} instead."
            )
        horizons = [h for h in horizons if h in present] or present

    # --- Load full_raw.npy + ts.npy for mid_{t+h} and regimes ----------
    btc_dir = os.path.join(cst.DATA_DIR, "BTC")
    full_raw = np.load(os.path.join(btc_dir, "full_raw.npy"))
    ts = np.load(os.path.join(btc_dir, "ts.npy"))

    for horizon in horizons:
        print(f"\n{'=' * 70}\nEvaluating horizon h={horizon}\n{'=' * 70}")
        model_df = _slice_horizon_df(model_df_all, horizon)
        baseline_df = (
            _slice_horizon_df(baseline_df_all, horizon)
            if not baseline_df_all.empty else baseline_df_all
        )
        meta_df = _meta_df_for_horizon(meta_records, horizon)
        _eval_one_horizon(
            config=config,
            horizon=horizon,
            model_df=model_df,
            baseline_df=baseline_df,
            meta_df=meta_df,
            full_raw=full_raw,
            ts=ts,
            dataset_name=dataset_name,
            seq_size=seq_size,
            seed=seed,
            forecast_dir=forecast_dir,
            base_run_dir=base_run_dir,
        )


def _eval_one_horizon(
    *,
    config: Config,
    horizon: int,
    model_df: pd.DataFrame,
    baseline_df: pd.DataFrame,
    meta_df: pd.DataFrame,
    full_raw: np.ndarray,
    ts: np.ndarray,
    dataset_name: str,
    seq_size: int,
    seed: int,
    forecast_dir: str,
    base_run_dir: str,
) -> None:
    """Compute + persist metrics for one horizon's sliced forecasts."""
    is_regression = is_regression_forecast_df(model_df)

    # Point mid_{t+h} for gross realization (classification + regression).
    model_df = _attach_mid_t_plus_h(model_df, full_raw, horizon)
    if not baseline_df.empty:
        baseline_df = _attach_mid_t_plus_h(baseline_df, full_raw, horizon)

    # --- Attach regimes -------------------------------------------------
    model_df = attach_regimes(
        model_df, full_raw, ts, regimes_file=config.experiment.regimes_file or None
    )
    regime_cols = list_regime_columns(model_df)
    if not baseline_df.empty:
        baseline_df = _attach_baseline_regimes(model_df, baseline_df, regime_cols)
        if is_regression:
            baseline_df = _ensure_regression_baseline_columns(model_df, baseline_df)

    # --- Output dir -----------------------------------------------------
    eval_dir = _resolve_eval_dir(
        config=config, horizon=horizon, seed=seed, base_run_dir=base_run_dir
    )
    os.makedirs(eval_dir, exist_ok=True)
    print(f"Writing eval outputs to: {eval_dir}")

    # --- Compute metrics ------------------------------------------------
    t0 = time.perf_counter()
    summary, long_rows = _compute_all(
        model_df=model_df,
        baseline_df=baseline_df,
        meta_df=meta_df,
        regime_cols=regime_cols,
        horizon=horizon,
        config=config,
        is_regression=is_regression,
    )
    print(f"Metrics computed in {time.perf_counter() - t0:.1f}s")

    # --- Persist --------------------------------------------------------
    # __about__ first so the JSON reads naturally top-to-bottom: what
    # this run was, then the pooled headline numbers, then breakdowns.
    final = {
        "__about__": {
            "dataset": dataset_name,
            "model": "TLOB",
            "task": "regression" if is_regression else "classification",
            "horizon": horizon,
            "seq_size": seq_size,
            "seed": seed,
            "trade_notional_usd": PNL_TRADE_NOTIONAL_USD,
            "return_thresholds_bp": list(config.experiment.return_thresholds_bp),
            "use_fold_alpha_as_threshold": config.experiment.use_fold_alpha_as_threshold,
            "net_cost_per_trade_bp": config.experiment.net_cost_per_trade_bp,
            "realization_price_mode": "point_mid_t_plus_h",
            "regime_columns": regime_cols,
            "forecast_dir": forecast_dir,
        },
        **summary,
    }
    metrics_json_path = os.path.join(eval_dir, "metrics.json")
    with open(metrics_json_path, "w") as f:
        json.dump(final, f, indent=2, default=str)
    print(f"  wrote {metrics_json_path}")

    long_df = pd.DataFrame(long_rows)
    long_path = os.path.join(eval_dir, "metrics_long.parquet")
    long_df.to_parquet(long_path, index=False)
    print(f"  wrote {long_path}  ({len(long_df)} rows)")

    # --- Plots ----------------------------------------------------------
    try:
        _make_summary_plot(
            model_df=model_df,
            baseline_df=baseline_df,
            long_df=long_df,
            horizon=horizon,
            is_regression=is_regression,
            out_path=os.path.join(eval_dir, "eval_summary.png"),
        )
    except Exception as e:
        # Plotting is best-effort; never fail the eval pipeline on it.
        print(f"  WARNING: plotting failed: {e!r}")


def _resolve_eval_dir(
    *, config: Config, horizon: int, seed: int, base_run_dir: str
) -> str:
    """Eval output folder for one horizon of this test.

    Default with experiment.name set: ``<base_run_dir>/eval/h{horizon}/``,
    keeping a test's metrics next to the forecasts they came from.

    Without a name, the legacy flat leaf
    ``eval_h{horizon}_reg{tag}_seed{seed}/`` is used so older eval outputs
    keep their paths. Override either with ``experiment.eval_dir`` (Hydra)
    or the ``TLOB_EVAL_DIR`` env var.
    """
    override = (config.experiment.eval_dir or "").strip()
    if override:
        return os.path.join(override, f"h{int(horizon)}")

    name = str(getattr(config.experiment, "name", "") or "").strip()
    if name:
        return os.path.join(base_run_dir, "eval", f"h{int(horizon)}")

    leaf = f"eval_h{horizon}_reg{_run_tag(config)}_seed{int(seed)}"
    env = os.environ.get("TLOB_EVAL_DIR", "").strip()
    if env:
        return os.path.join(env, leaf)
    return os.path.join(cst.DIR_SAVED_MODEL, "TLOB", leaf)


def _run_tag(config: Config) -> str:
    """Suffix matching run_walkforward.py directory tagging."""
    return cst.wf_run_tag(
        bool(config.model.hyperparameters_fixed.get("use_dual_attention", False)),
        bool(getattr(config.experiment, "include_ofi", False)),
    )


# --------------------------------------------------------------------- #
# Loading & key-alignment helpers
# --------------------------------------------------------------------- #


def _load_all_fold_parquets(forecast_dir: str, *, kind: str) -> pd.DataFrame:
    """Glob and concat all fold parquets of the given kind.
    kind='model' -> fold_XXXX.parquet,  kind='baseline' -> fold_XXXX_baseline.parquet."""
    pattern = "fold_*_baseline.parquet" if kind == "baseline" else "fold_*.parquet"
    paths = sorted(glob.glob(os.path.join(forecast_dir, pattern)))
    if kind == "model":
        # Glob "fold_*.parquet" greedily includes baselines too — filter them out.
        paths = [p for p in paths if not p.endswith("_baseline.parquet")]
    if not paths:
        return pd.DataFrame()
    dfs = [pd.read_parquet(p) for p in paths]
    out = pd.concat(dfs, ignore_index=True)
    return out.sort_values(["fold_idx", "global_idx"]).reset_index(drop=True)


def _resolve_eval_horizons(config: Config) -> list[int]:
    """Horizon list to evaluate. Prefers experiment.horizons; falls back to
    the scalar experiment.horizon for legacy single-horizon runs."""
    raw = list(config.experiment.horizons) if config.experiment.horizons else []
    if not raw:
        raw = [int(config.experiment.horizon)]
    seen: set[int] = set()
    out: list[int] = []
    for h in raw:
        h = int(h)
        if h not in seen:
            out.append(h)
            seen.add(h)
    return out


_PRED_H_RE = re.compile(r"^pred_return_bp_h(\d+)$")


def _present_horizons(df: pd.DataFrame) -> list[int]:
    """Horizons inferable from per-horizon prediction columns, sorted."""
    hs = []
    for col in df.columns:
        m = _PRED_H_RE.match(col)
        if m:
            hs.append(int(m.group(1)))
    return sorted(hs)


def _slice_horizon_df(df: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Project a multi-horizon forecast frame onto one horizon, exposing the
    generic ``true_return_bp`` / ``pred_return_bp`` columns the metric
    helpers expect. Falls back to legacy single-horizon frames unchanged."""
    true_col = f"true_return_bp_h{horizon}"
    pred_col = f"pred_return_bp_h{horizon}"
    if pred_col not in df.columns or true_col not in df.columns:
        # Legacy single-horizon parquet already has the generic columns.
        if "pred_return_bp" in df.columns and "true_return_bp" in df.columns:
            return df.copy()
        raise KeyError(
            f"Forecast frame lacks columns for horizon {horizon} "
            f"({pred_col!r}/{true_col!r}) and has no legacy generic columns."
        )
    keep = [
        c for c in df.columns
        if not c.startswith("pred_return_bp_h") and not c.startswith("true_return_bp_h")
    ]
    out = df[keep].copy()
    out["true_return_bp"] = df[true_col].to_numpy()
    out["pred_return_bp"] = df[pred_col].to_numpy()
    return out


def _load_meta_records(forecast_dir: str) -> list[dict]:
    """Load raw per-fold meta dicts (horizon-agnostic)."""
    paths = sorted(glob.glob(os.path.join(forecast_dir, "fold_*_meta.json")))
    records = []
    for p in paths:
        with open(p, "r") as f:
            records.append(json.load(f))
    return records


def _meta_df_for_horizon(records: list[dict], horizon: int) -> pd.DataFrame:
    """Build the per-fold meta DataFrame for one horizon.

    Handles both multi-horizon metas (alpha_from_train_bp / target_stats are
    dicts keyed by ``h{H}``) and legacy single-horizon metas (scalars)."""
    key = f"h{horizon}"
    rows = []
    for m in records:
        alpha_bp = m.get("alpha_from_train_bp")
        if isinstance(alpha_bp, dict):
            alpha = float(alpha_bp.get(key, float("nan")))
        elif alpha_bp is not None:
            alpha = float(alpha_bp)
        else:
            alpha = float(m.get("alpha_from_train", float("nan"))) * cst.BP_SCALE

        ts_all = m.get("target_stats", {})
        th = ts_all.get(key, {}) if isinstance(ts_all, dict) and key in ts_all else (
            ts_all if isinstance(ts_all, dict) else {}
        )

        rows.append({
            "fold_idx": int(m["fold"]["idx"]),
            "alpha_from_train_bp": alpha,
            "target_mean_bp": float(th.get("mean_bp", float("nan"))) if isinstance(th, dict) else float("nan"),
            "target_std_bp": float(th.get("std_bp", float("nan"))) if isinstance(th, dict) else float("nan"),
            "epochs_run": int(m.get("epochs_run", 0)),
            "best_val_loss": (
                float(m["best_val_loss"]) if m.get("best_val_loss") is not None else float("nan")
            ),
            "fit_secs": float(m.get("fit_secs", float("nan"))),
            "test_secs": float(m.get("test_secs", float("nan"))),
        })
    return pd.DataFrame(rows).sort_values("fold_idx").reset_index(drop=True)


def _assert_keys_aligned(model_df: pd.DataFrame, baseline_df: pd.DataFrame) -> None:
    if baseline_df.empty:
        # Eval is still meaningful without baseline; warn and move on.
        print("  WARNING: no baseline parquets found; baseline metrics will be empty.")
        return
    if len(model_df) != len(baseline_df):
        raise RuntimeError(
            f"Row count mismatch: model={len(model_df)} vs baseline={len(baseline_df)}. "
            f"Re-run 2b to ensure baseline_*.parquet was written for every fold."
        )
    if not (model_df["global_idx"].to_numpy() == baseline_df["global_idx"].to_numpy()).all():
        raise RuntimeError(
            "global_idx columns of model and baseline parquets do not match row-for-row. "
            "Check that 2b's baseline writer uses the same row keying as the model writer."
        )


def _attach_baseline_regimes(
    model_df: pd.DataFrame,
    baseline_df: pd.DataFrame,
    regime_cols: list[str],
) -> pd.DataFrame:
    """Copy regime tags from model onto baseline without duplicating
    forecast columns (merging ``true_return_bp`` twice creates _x/_y
    suffixes and breaks ``compute_all_regression_metrics``)."""
    to_copy = [c for c in regime_cols if c not in baseline_df.columns]
    if not to_copy:
        return baseline_df
    return baseline_df.merge(
        model_df[["global_idx", *to_copy]],
        on="global_idx",
        how="left",
        validate="one_to_one",
    )


def _ensure_regression_baseline_columns(
    model_df: pd.DataFrame,
    baseline_df: pd.DataFrame,
) -> pd.DataFrame:
    """Guarantee baseline has regression forecast columns after merges."""
    need = [c for c in ("true_return_bp", "pred_return_bp") if c not in baseline_df.columns]
    if not need:
        return baseline_df
    have = ["global_idx"] + [c for c in need if c in model_df.columns]
    if len(have) == 1:
        raise RuntimeError(
            "Baseline parquet missing true_return_bp/pred_return_bp and "
            "model forecasts lack columns to recover them. Re-run walk-forward "
            "2b or use matching regression baseline parquets."
        )
    return baseline_df.merge(
        model_df[have],
        on="global_idx",
        how="left",
        validate="one_to_one",
    )


def _attach_mid_t_plus_h(
    df: pd.DataFrame, full_raw: np.ndarray, horizon: int
) -> pd.DataFrame:
    """Add `mid_t_plus_h` (look-ahead mid-price `horizon` ticks past
    `global_idx`). Rows where t+h would fall off the end of full_raw
    get NaN — the realization helper filters those out gracefully."""
    out = df.copy()
    g = out["global_idx"].to_numpy()
    target = g + horizon
    n = full_raw.shape[0]
    valid = target < n
    mid_t_h = np.full(g.shape, np.nan, dtype=np.float64)
    mid_t_h[valid] = (full_raw[target[valid], 0] + full_raw[target[valid], 2]) / 2.0
    out["mid_t_plus_h"] = mid_t_h
    return out


# --------------------------------------------------------------------- #
# Metric aggregation
# --------------------------------------------------------------------- #


def _compute_all(
    *,
    model_df: pd.DataFrame,
    baseline_df: pd.DataFrame,
    meta_df: pd.DataFrame,
    regime_cols: list[str],
    horizon: int,
    config: Config,
    is_regression: bool,
) -> tuple[dict, list[dict]]:
    """Aggregate metrics across pool / per-fold / per-regime, for model
    and baseline. Returns (summary_dict, long_form_rows)."""

    def _slice_metrics(df: pd.DataFrame, fold_alpha_bp: Optional[float] = None) -> dict:
        if is_regression:
            return compute_all_regression_metrics(
                df,
                mid_t_plus_h=df["mid_t_plus_h"].to_numpy(),
                fixed_thresholds_bp=config.experiment.return_thresholds_bp,
                use_fold_alpha=config.experiment.use_fold_alpha_as_threshold,
                fold_alpha_bp=fold_alpha_bp,
                net_cost_per_trade_bp=config.experiment.net_cost_per_trade_bp,
            )
        return compute_all_metrics(df, mid_t_plus_h=df["mid_t_plus_h"].to_numpy())

    def _to_long(metrics: dict, base_keys: dict) -> list[dict]:
        if is_regression:
            return metrics_to_long_rows_regression(metrics, base_keys=base_keys)
        return metrics_to_long_rows(metrics, base_keys=base_keys)

    alpha_by_fold = {}
    if not meta_df.empty and "alpha_from_train_bp" in meta_df.columns:
        alpha_by_fold = dict(
            zip(meta_df["fold_idx"].astype(int), meta_df["alpha_from_train_bp"])
        )

    summary: dict = {}
    long_rows: list[dict] = []

    # ---- Pooled --------------------------------------------------------
    summary["pooled"] = {
        "model": _slice_metrics(model_df),
        "baseline": _slice_metrics(baseline_df) if not baseline_df.empty else None,
    }
    if is_regression:
        summary["benchmark"] = {
            "description": (
                "Paper-style vector metrics on pooled pred_return_bp. "
                "vs_training_labels compares against true_return_bp; "
                "vs_point_returns compares against "
                "(mid_{t+h}-mid_t)/mid_t in bp."
            ),
            "model": _benchmark_metrics(model_df),
            "baseline": _benchmark_metrics(baseline_df) if not baseline_df.empty else None,
        }
    # NOTE: segment_value is ALWAYS stored as a string in long_rows.
    # Some segments are numeric (fold idx, vol_quartile, hour_of_day),
    # others are string (regime labels). A single-type column makes
    # parquet/Arrow serialisation strict-mode-friendly and downstream
    # filtering uniform (`df[df.segment_value == "3"]`).
    long_rows.extend(_to_long(
        summary["pooled"]["model"],
        base_keys={"segment_type": "pooled", "segment_value": "all", "side": "model"},
    ))
    if summary["pooled"]["baseline"] is not None:
        long_rows.extend(_to_long(
            summary["pooled"]["baseline"],
            base_keys={"segment_type": "pooled", "segment_value": "all", "side": "baseline"},
        ))

    # ---- Per fold -----------------------------------------------------
    summary["per_fold"] = {"model": [], "baseline": []}
    for fold_idx, sub in model_df.groupby("fold_idx", sort=True):
        m = _slice_metrics(sub, fold_alpha_bp=alpha_by_fold.get(int(fold_idx)))
        summary["per_fold"]["model"].append({"fold_idx": int(fold_idx), **m})
        long_rows.extend(_to_long(
            m, base_keys={
                "segment_type": "fold",
                "segment_value": str(int(fold_idx)),
                "side": "model",
            }
        ))
    if not baseline_df.empty:
        for fold_idx, sub in baseline_df.groupby("fold_idx", sort=True):
            m = _slice_metrics(sub, fold_alpha_bp=alpha_by_fold.get(int(fold_idx)))
            summary["per_fold"]["baseline"].append({"fold_idx": int(fold_idx), **m})
            long_rows.extend(_to_long(
                m, base_keys={
                    "segment_type": "fold",
                    "segment_value": str(int(fold_idx)),
                    "side": "baseline",
                }
            ))

    summary["per_fold_summary"] = {
        "model": _scalarwise_summary(summary["per_fold"]["model"], is_regression),
        "baseline": _scalarwise_summary(summary["per_fold"]["baseline"], is_regression),
    }

    # ---- Per regime ---------------------------------------------------
    summary["per_regime"] = {}
    for col in regime_cols:
        model_buckets = []
        baseline_buckets = []
        for value, sub in model_df.groupby(col, sort=True, dropna=False):
            m = _slice_metrics(sub)
            model_buckets.append({"regime_value": _jsonable(value), **m})
            long_rows.extend(_to_long(
                m, base_keys={
                    "segment_type": f"regime:{col}",
                    "segment_value": str(_jsonable(value)),
                    "side": "model",
                }
            ))
        if not baseline_df.empty:
            for value, sub in baseline_df.groupby(col, sort=True, dropna=False):
                m = _slice_metrics(sub)
                baseline_buckets.append({"regime_value": _jsonable(value), **m})
                long_rows.extend(_to_long(
                    m, base_keys={
                        "segment_type": f"regime:{col}",
                        "segment_value": str(_jsonable(value)),
                        "side": "baseline",
                    }
                ))
        summary["per_regime"][col] = {"model": model_buckets, "baseline": baseline_buckets}

    # ---- Training-context summary (from meta files) -------------------
    if not meta_df.empty:
        summary["training_context"] = {
            "n_folds": int(len(meta_df)),
            "epochs_run_total": int(meta_df["epochs_run"].sum()),
            "epochs_run_per_fold_mean": float(meta_df["epochs_run"].mean()),
            "best_val_loss_mean": float(meta_df["best_val_loss"].mean(skipna=True)),
            "fit_secs_total": float(meta_df["fit_secs"].sum()),
            "test_secs_total": float(meta_df["test_secs"].sum()),
        }

    return summary, long_rows


def _benchmark_metrics(df: pd.DataFrame) -> dict:
    """Benchmark formulas from the model-metrics PDF for regression outputs."""
    pred_bp = df["pred_return_bp"].to_numpy(dtype=np.float64)
    mid_t = df["mid_price"].to_numpy(dtype=np.float64)
    mid_t_plus_h = df["mid_t_plus_h"].to_numpy(dtype=np.float64)
    return {
        "vs_training_labels": compute_benchmark_metrics(
            df["true_return_bp"].to_numpy(dtype=np.float64),
            pred_bp,
        ),
        "vs_point_returns": compute_benchmark_metrics_point_returns(
            pred_bp,
            mid_t,
            mid_t_plus_h,
        ),
    }


def _scalarwise_summary(per_fold: list[dict], is_regression: bool) -> dict:
    if not per_fold:
        if is_regression:
            return {
                "target_pearson_ic_mean": float("nan"),
                "target_pearson_ic_std": float("nan"),
                "realized_pearson_ic_mean": float("nan"),
                "realized_pearson_ic_std": float("nan"),
                "directional_accuracy_mean": float("nan"),
                "directional_accuracy_std": float("nan"),
            }
        return {
            "accuracy_mean": float("nan"), "accuracy_std": float("nan"),
            "macro_f1_mean": float("nan"), "macro_f1_std": float("nan"),
            "mean_gross_bp_mean": float("nan"), "mean_gross_bp_std": float("nan"),
            "total_gross_pnl_usd_sum": 0.0,
        }
    if is_regression:
        target_pears = np.array(
            [f["regression"]["target_pearson_ic"] for f in per_fold], dtype=np.float64
        )
        realized_pears = np.array(
            [f["regression"]["realized_pearson_ic"] for f in per_fold], dtype=np.float64
        )
        dirs = np.array(
            [f["regression"]["directional_accuracy"] for f in per_fold], dtype=np.float64
        )
        return {
            "target_pearson_ic_mean": float(np.nanmean(target_pears)),
            "target_pearson_ic_std": float(np.nanstd(target_pears)),
            "realized_pearson_ic_mean": float(np.nanmean(realized_pears)),
            "realized_pearson_ic_std": float(np.nanstd(realized_pears)),
            "directional_accuracy_mean": float(np.nanmean(dirs)),
            "directional_accuracy_std": float(np.nanstd(dirs)),
        }
    accs = np.array([f["classification"]["accuracy"] for f in per_fold], dtype=np.float64)
    f1s = np.array([f["classification"]["macro_f1"] for f in per_fold], dtype=np.float64)
    bps = np.array(
        [f["realization"]["mean_gross_realization_per_sample_bp"] for f in per_fold],
        dtype=np.float64,
    )
    pnls = np.array(
        [f["realization"]["total_gross_pnl_usd"] for f in per_fold], dtype=np.float64
    )
    return {
        "accuracy_mean": float(np.nanmean(accs)),
        "accuracy_std": float(np.nanstd(accs)),
        "macro_f1_mean": float(np.nanmean(f1s)),
        "macro_f1_std": float(np.nanstd(f1s)),
        "mean_gross_bp_mean": float(np.nanmean(bps)),
        "mean_gross_bp_std": float(np.nanstd(bps)),
        "total_gross_pnl_usd_sum": float(np.nansum(pnls)),
    }


def _jsonable(v):
    """Coerce numpy / pandas / NaN values to plain Python so json.dump
    doesn't choke. Strings, ints, floats pass through."""
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return float(v) if np.isfinite(v) else None
    if v is None:
        return None
    try:
        return str(v) if not isinstance(v, (int, float, str, bool)) else v
    except Exception:
        return str(v)


# --------------------------------------------------------------------- #
# Plotting
# --------------------------------------------------------------------- #


def _make_summary_plot(
    *,
    model_df: pd.DataFrame,
    baseline_df: pd.DataFrame,
    long_df: pd.DataFrame,
    horizon: int,
    is_regression: bool,
    out_path: str,
) -> None:
    """4-panel diagnostic. Matplotlib only, no seaborn, no LaTeX — keeps
    the deps slim and renders headlessly on the cluster."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Per-fold series (one point per fold).
    fold = long_df[long_df["segment_type"] == "fold"].copy()
    fold["segment_value"] = fold["segment_value"].astype(int)

    def _series(side: str, metric: str) -> tuple[np.ndarray, np.ndarray]:
        s = fold[(fold["side"] == side) & (fold["metric"] == metric)]
        s = s.sort_values("segment_value")
        return s["segment_value"].to_numpy(), s["value"].to_numpy()

    fig, axes = plt.subplots(2, 2, figsize=(15, 10))

    metric_panel1 = "regression_target_pearson_ic" if is_regression else "macro_f1"
    metric_panel2 = (
        "realization_fold_alpha_mean_gross_realization_per_sample_bp"
        if is_regression
        else "realization_mean_gross_realization_per_sample_bp"
    )

    x_m, y_m = _series("model", metric_panel1)
    axes[0, 0].plot(x_m, y_m, marker="o", label="TLOB", linewidth=1.2)
    if not baseline_df.empty:
        x_b, y_b = _series("baseline", metric_panel1)
        axes[0, 0].plot(x_b, y_b, marker="x", label="baseline", linewidth=1.0, alpha=0.7)
    axes[0, 0].set_title("Per-fold target Pearson IC" if is_regression else "Per-fold macro F1")
    axes[0, 0].set_xlabel("fold idx")
    axes[0, 0].set_ylabel("target Pearson IC" if is_regression else "macro F1")
    axes[0, 0].grid(alpha=0.3)
    axes[0, 0].legend()

    if is_regression:
        # Upper right: directional realization vs perfect-sign oracle.
        # y is already in bp — no extra *1e4 scaling.
        real_df = directional_realization_per_fold(model_df)
        pooled = compute_directional_realization_vs_oracle(
            model_df["true_return_bp"].to_numpy(dtype=np.float64),
            model_df["pred_return_bp"].to_numpy(dtype=np.float64),
        )
        skill = pooled["directional_skill_ratio"]
        skill_txt = f"{skill:.1%}" if np.isfinite(skill) else "n/a"
        if not real_df.empty:
            axes[0, 1].plot(
                real_df["fold_idx"],
                real_df["model_realization_bp"],
                marker="o",
                label="TLOB mean(sign(ŷ)·y)",
                linewidth=1.2,
            )
            axes[0, 1].plot(
                real_df["fold_idx"],
                real_df["oracle_sign_only_bp"],
                marker="s",
                linestyle="--",
                color="C3",
                label="oracle mean(|y|)",
                linewidth=1.2,
                alpha=0.85,
            )
        axes[0, 1].axhline(0, color="k", linewidth=0.5)
        axes[0, 1].set_title(
            f"Directional realization vs oracle (pooled skill={skill_txt}), h={horizon}"
        )
        axes[0, 1].set_xlabel("fold idx")
        axes[0, 1].set_ylabel("bp per sample")
        axes[0, 1].grid(alpha=0.3)
        axes[0, 1].legend(fontsize=8)
    else:
        x_m, y_m = _series("model", metric_panel2)
        axes[0, 1].plot(x_m, y_m, marker="o", label="TLOB", linewidth=1.2)
        if not baseline_df.empty:
            x_b, y_b = _series("baseline", metric_panel2)
            if x_b.size:
                axes[0, 1].plot(x_b, y_b, marker="x", label="baseline", linewidth=1.0, alpha=0.7)
        axes[0, 1].axhline(0, color="k", linewidth=0.5)
        axes[0, 1].set_title(f"Per-fold mean gross PnL (bp), horizon={horizon}")
        axes[0, 1].set_xlabel("fold idx")
        axes[0, 1].set_ylabel("bp")
        axes[0, 1].grid(alpha=0.3)
        axes[0, 1].legend()

    # --- Panel 3 & 4: per-regime macro_f1 and per-regime mean PnL ---
    # Pick the first available regime axis (defaults guarantee
    # vol_quartile exists).
    regime_rows = long_df[long_df["segment_type"].str.startswith("regime:", na=False)]
    regime_kind = (
        "regime:vol_quartile" if "regime:vol_quartile" in regime_rows["segment_type"].unique()
        else (regime_rows["segment_type"].iloc[0] if not regime_rows.empty else None)
    )
    if regime_kind:
        rk = regime_rows[regime_rows["segment_type"] == regime_kind].copy()
        order = sorted(rk["segment_value"].astype(str).unique())

        def _bar(side: str, metric: str, ax, title: str):
            s = rk[(rk["side"] == side) & (rk["metric"] == metric)]
            s = s.set_index(s["segment_value"].astype(str)).reindex(order)
            return s["value"].to_numpy()

        m1 = "regression_target_pearson_ic" if is_regression else "macro_f1"
        m2 = metric_panel2
        f1_model = _bar("model", m1, None, "")
        pnl_model = _bar("model", m2, None, "")

        idx = np.arange(len(order))
        width = 0.4

        axes[1, 0].bar(idx - width / 2, f1_model, width, label="TLOB")
        if not baseline_df.empty:
            f1_base = _bar("baseline", m1, None, "")
            axes[1, 0].bar(idx + width / 2, f1_base, width, label="baseline", alpha=0.7)
        axes[1, 0].set_xticks(idx)
        axes[1, 0].set_xticklabels(order, rotation=0)
        axes[1, 0].set_title(
            f"Target Pearson IC by {regime_kind.split(':')[1]}"
            if is_regression
            else f"Macro F1 by {regime_kind.split(':')[1]}"
        )
        axes[1, 0].set_ylabel("target Pearson IC" if is_regression else "macro F1")
        axes[1, 0].grid(alpha=0.3, axis="y")
        axes[1, 0].legend()

        axes[1, 1].bar(idx - width / 2, pnl_model, width, label="TLOB")
        if not baseline_df.empty:
            pnl_base = _bar(
                "baseline",
                "realization_mean_gross_realization_per_sample_bp",
                None,
                "",
            )
            axes[1, 1].bar(idx + width / 2, pnl_base, width, label="baseline", alpha=0.7)
        axes[1, 1].axhline(0, color="k", linewidth=0.5)
        axes[1, 1].set_xticks(idx)
        axes[1, 1].set_xticklabels(order, rotation=0)
        axes[1, 1].set_title(f"Mean PnL (bp) by {regime_kind.split(':')[1]}")
        axes[1, 1].set_ylabel("bp per sample")
        axes[1, 1].grid(alpha=0.3, axis="y")
        axes[1, 1].legend()
    else:
        axes[1, 0].set_axis_off()
        axes[1, 1].set_axis_off()

    fig.suptitle(
        f"Walk-forward eval — horizon={horizon}, "
        f"{model_df['fold_idx'].nunique()} folds, {len(model_df)} samples",
        fontsize=13,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    import matplotlib.pyplot as plt
    plt.close(fig)
    print(f"  wrote {out_path}")
