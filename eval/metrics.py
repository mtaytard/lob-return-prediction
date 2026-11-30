"""Pure metric helpers used by run_walkforward_eval.

All functions are pure: they take numpy arrays / DataFrames in, return
dicts of scalars out. No I/O, no global state. This makes the
walk-forward eval pipeline trivial to unit-test and re-run.

Walk-forward regression realization uses point mids at decision time t
and t+h (see ``compute_return_realization_metrics``). Training targets
are future-only smoothed ``pct_change`` (smoothed future mid vs point
mid at the decision tick); only eval PnL uses point prices at both ends.

Conventions (inherited verbatim from the previous PhD project's
Realization_stable_alpha.py so cross-project numbers stay comparable):
    - Labels and predictions use the 3-class convention
          0 = up, 1 = stationary, 2 = down
    - PnL signal: s_t = +1 for pred==0 (up), -1 for pred==2 (down),
      0 for pred==1 (stationary). Gross return per sample is
          s_t * (mid_{t+h} - mid_t) / mid_t
      with mid_t = (best_ask + best_bid) / 2 at the prediction time.
    - $100 fixed notional per executed trade (s_t != 0).
"""

from __future__ import annotations

from typing import Iterable, Optional

import numpy as np
import pandas as pd

import constants as cst
from utils.utils_data import (
    pred_returns_to_signal,
    returns_to_class_labels,
)


CLASS_LABELS = {0: "up", 1: "stationary", 2: "down"}
PNL_TRADE_NOTIONAL_USD = 100.0  # match prev PhD project


def per_class_metrics(y_true: np.ndarray, y_pred: np.ndarray, cls: int) -> dict:
    """Per-class precision/recall/F1/support. Identical to the helper
    in Realization_stable_alpha.py so cross-project comparisons are
    apples-to-apples."""
    tp = int(np.sum((y_true == cls) & (y_pred == cls)))
    fp = int(np.sum((y_true != cls) & (y_pred == cls)))
    fn = int(np.sum((y_true == cls) & (y_pred != cls)))
    support = int(np.sum(y_true == cls))
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2.0 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1-score": float(f1),
        "support": float(support),
    }


def compute_classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Per-class + macro-avg + accuracy. Returns the same JSON shape as
    the prev PhD project's test_metrics_h{H}.json (minus the "inference"
    block, which is single-mode-only)."""
    if y_true.size == 0:
        return {
            "accuracy": float("nan"),
            "macro_precision": float("nan"),
            "macro_recall": float("nan"),
            "macro_f1": float("nan"),
            "per_class": {
                name: {"precision": 0.0, "recall": 0.0, "f1-score": 0.0, "support": 0.0}
                for name in CLASS_LABELS.values()
            },
            "n_samples": 0,
        }

    up = per_class_metrics(y_true, y_pred, 0)
    stationary = per_class_metrics(y_true, y_pred, 1)
    down = per_class_metrics(y_true, y_pred, 2)
    return {
        "accuracy": float(np.mean(y_true == y_pred)),
        "macro_precision": float((up["precision"] + stationary["precision"] + down["precision"]) / 3.0),
        "macro_recall": float((up["recall"] + stationary["recall"] + down["recall"]) / 3.0),
        "macro_f1": float((up["f1-score"] + stationary["f1-score"] + down["f1-score"]) / 3.0),
        "per_class": {
            "up": up,
            "stationary": stationary,
            "down": down,
        },
        "n_samples": int(y_true.size),
    }


def compute_realization_metrics(
    y_pred: np.ndarray,
    mid_t: np.ndarray,
    mid_t_plus_h: np.ndarray,
    trade_notional_usd: float = PNL_TRADE_NOTIONAL_USD,
) -> dict:
    """PnL realization. Inherited 1:1 from
    Realization_stable_alpha.py — same s_t sign convention, same
    gross-return formula, same fixed-notional dollar PnL.

    Parameters
    ----------
    y_pred           : (N,) int8 predictions in {0,1,2}
    mid_t            : (N,) float64 mid-prices at the prediction time
    mid_t_plus_h     : (N,) float64 mid-prices `horizon` ticks later
                       (NaN-filled for rows where t+h falls off the end)
    trade_notional_usd : per-executed-trade notional (default $100)
    """
    if y_pred.size == 0:
        return {
            "mean_gross_realization_per_sample_bp": float("nan"),
            "num_executed_trades": 0,
            "total_gross_pnl_usd": 0.0,
            "average_gross_pnl_per_trade_usd": 0.0,
            "win_rate": float("nan"),
            "n_samples": 0,
        }

    s_t = np.where(y_pred == 2, -1, np.where(y_pred == 0, 1, 0)).astype(np.int8)

    # Drop rows where mid_{t+h} is NaN (no future tick available). These
    # rows don't contribute to PnL — they shouldn't be in the test set
    # in the first place if the -1 sentinel filter worked, but defensive
    # NaN handling here is cheap insurance.
    valid = np.isfinite(mid_t_plus_h) & np.isfinite(mid_t) & (mid_t > 0)
    if not valid.any():
        return {
            "mean_gross_realization_per_sample_bp": float("nan"),
            "num_executed_trades": 0,
            "total_gross_pnl_usd": 0.0,
            "average_gross_pnl_per_trade_usd": 0.0,
            "win_rate": float("nan"),
            "n_samples": 0,
        }

    s_t_v = s_t[valid]
    mid_t_v = mid_t[valid]
    mid_t_h_v = mid_t_plus_h[valid]

    gross_returns = s_t_v * ((mid_t_h_v - mid_t_v) / mid_t_v)
    trade_mask = s_t_v != 0
    trade_returns = gross_returns[trade_mask]
    trade_pnl_usd = trade_notional_usd * trade_returns

    return {
        "mean_gross_realization_per_sample_bp": float(np.mean(gross_returns) * 1e4),
        "num_executed_trades": int(trade_pnl_usd.size),
        "total_gross_pnl_usd": float(np.sum(trade_pnl_usd)),
        "average_gross_pnl_per_trade_usd": (
            float(np.mean(trade_pnl_usd)) if trade_pnl_usd.size > 0 else 0.0
        ),
        # Extra knob over the prev project, useful for sanity checks:
        # what fraction of executed trades were profitable?
        "win_rate": (
            float(np.mean(trade_pnl_usd > 0)) if trade_pnl_usd.size > 0 else float("nan")
        ),
        "n_samples": int(s_t_v.size),
    }


def compute_directional_realization_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict:
    """Label-based realization metrics (no prices).

    This is the exact scoring the user described: sign(pred) * sign(true),
    where sign(class)=+1 for up (0), -1 for down (2), and 0 for stationary (1).

    - A trade is considered executed when pred in {0,2}.
    - Per-trade directional PnL is:
        +1  correct direction (up/up or down/down)
         0  predicted trade but true stationary
        -1  wrong direction (up/down or down/up)

    These metrics answer "how often does the classifier get the direction right?"
    independently of return magnitudes, spreads, or fees.
    """
    if y_pred.size == 0:
        return {
            "num_executed_trades": 0,
            "win_rate": float("nan"),
            "mean_pnl_per_trade": float("nan"),
            "mean_pnl_per_sample": float("nan"),
            "n_samples": 0,
        }

    s_pred = np.where(y_pred == 2, -1, np.where(y_pred == 0, 1, 0)).astype(np.int8)
    s_true = np.where(y_true == 2, -1, np.where(y_true == 0, 1, 0)).astype(np.int8)

    pnl_per_sample = (s_pred * s_true).astype(np.int8)
    trade_mask = s_pred != 0
    pnl_trades = pnl_per_sample[trade_mask]

    return {
        "num_executed_trades": int(pnl_trades.size),
        "win_rate": (float(np.mean(pnl_trades > 0)) if pnl_trades.size > 0 else float("nan")),
        "mean_pnl_per_trade": (float(np.mean(pnl_trades)) if pnl_trades.size > 0 else float("nan")),
        "mean_pnl_per_sample": float(np.mean(pnl_per_sample)),
        "n_samples": int(y_pred.size),
    }


def compute_all_metrics(
    df: pd.DataFrame,
    mid_t_plus_h: np.ndarray,
    label_col: str = "true",
    pred_col: str = "pred",
    mid_col: str = "mid_price",
    trade_notional_usd: float = PNL_TRADE_NOTIONAL_USD,
) -> dict:
    """Convenience: combines classification + realization metrics for one
    slice of the predictions DataFrame. The caller is responsible for
    ensuring `mid_t_plus_h` is row-aligned with `df`."""
    y_true = df[label_col].to_numpy()
    y_pred = df[pred_col].to_numpy()
    mid_t = df[mid_col].to_numpy()
    return {
        "classification": compute_classification_metrics(y_true, y_pred),
        "realization": compute_realization_metrics(
            y_pred=y_pred,
            mid_t=mid_t,
            mid_t_plus_h=mid_t_plus_h,
            trade_notional_usd=trade_notional_usd,
        ),
        "directional_realization": compute_directional_realization_metrics(
            y_true=y_true,
            y_pred=y_pred,
        ),
    }


def _safe_pearson(a: np.ndarray, b: np.ndarray) -> float:
    if a.size < 2 or np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def _safe_spearman(a: np.ndarray, b: np.ndarray) -> float:
    if a.size < 2:
        return float("nan")
    ra = pd.Series(a).rank(method="average").to_numpy()
    rb = pd.Series(b).rank(method="average").to_numpy()
    return _safe_pearson(ra, rb)


def compute_directional_realization_vs_oracle(
    y_true_bp: np.ndarray,
    y_pred_bp: np.ndarray,
) -> dict:
    """Directional edge vs a perfect-sign oracle on the same return vector.

    Model:  mean(sign(y_hat) * y)  — average signed true return when trading
            in the predicted direction (bp; ``realization_bps`` in the paper
            benchmark when y is already in bp).
    Oracle: mean(|y|) = mean(sign(y) * y) — ceiling for a sign-only strategy
            that always knows the true direction (bp).

    directional_skill_ratio = model / oracle  (1.0 = perfect direction every
    tick; 0 = no edge; <0 = systematically wrong).
    """
    valid = np.isfinite(y_true_bp) & np.isfinite(y_pred_bp)
    if not valid.any():
        return {
            "model_realization_bp": float("nan"),
            "oracle_sign_only_bp": float("nan"),
            "directional_skill_ratio": float("nan"),
            "n_samples": 0,
        }
    y = y_true_bp[valid].astype(np.float64)
    yhat = y_pred_bp[valid].astype(np.float64)
    model_real = float(np.mean(np.sign(yhat) * y))
    oracle_real = float(np.mean(np.abs(y)))
    ratio = (
        model_real / oracle_real
        if oracle_real > 1e-12
        else float("nan")
    )
    return {
        "model_realization_bp": model_real,
        "oracle_sign_only_bp": oracle_real,
        "directional_skill_ratio": ratio,
        "n_samples": int(y.size),
    }


def directional_realization_per_fold(
    df: pd.DataFrame,
    *,
    true_col: str = "true_return_bp",
    pred_col: str = "pred_return_bp",
) -> pd.DataFrame:
    """Per-fold model realization and oracle ceiling (for eval_summary plots)."""
    rows: list[dict] = []
    for fold_idx, sub in df.groupby("fold_idx", sort=True):
        m = compute_directional_realization_vs_oracle(
            sub[true_col].to_numpy(dtype=np.float64),
            sub[pred_col].to_numpy(dtype=np.float64),
        )
        if m["n_samples"] == 0:
            continue
        rows.append({"fold_idx": int(fold_idx), **m})
    if not rows:
        return pd.DataFrame(
            columns=[
                "fold_idx",
                "model_realization_bp",
                "oracle_sign_only_bp",
                "directional_skill_ratio",
                "n_samples",
            ]
        )
    return pd.DataFrame(rows).sort_values("fold_idx").reset_index(drop=True)


def compute_benchmark_metrics(
    y_true_bp: np.ndarray,
    y_pred_bp: np.ndarray,
) -> dict:
    """Paper-style vector metrics for comparing against prior results.

    The PDF formulas assume fractional returns and multiply by 1e4 for
    Bps. This pipeline stores returns in basis points already, so the
    Bps formulas reduce to means over the bp vectors.
    """
    valid = np.isfinite(y_true_bp) & np.isfinite(y_pred_bp)
    if not valid.any():
        return {
            "corr": float("nan"),
            "scaling": float("nan"),
            "realization_bps": float("nan"),
            "abs_yhat_bps": float("nan"),
            "n_samples": 0,
        }

    y = y_true_bp[valid].astype(np.float64)
    yhat = y_pred_bp[valid].astype(np.float64)
    yyhat = float(np.dot(yhat, y))
    yhat_norm_sq = float(np.dot(yhat, yhat))
    y_norm_sq = float(np.dot(y, y))

    corr = (
        yyhat / np.sqrt(yhat_norm_sq) / np.sqrt(y_norm_sq)
        if yhat_norm_sq > 0.0 and y_norm_sq > 0.0
        else float("nan")
    )
    scaling = yyhat / yhat_norm_sq if yhat_norm_sq > 0.0 else float("nan")

    directional = compute_directional_realization_vs_oracle(y, yhat)
    return {
        "corr": float(corr),
        "scaling": float(scaling),
        "realization_bps": directional["model_realization_bp"],
        "oracle_sign_only_bps": directional["oracle_sign_only_bp"],
        "directional_skill_ratio": directional["directional_skill_ratio"],
        "abs_yhat_bps": float(np.mean(np.abs(yhat))),
        "n_samples": int(y.size),
    }


def compute_benchmark_metrics_point_returns(
    y_pred_bp: np.ndarray,
    mid_t: np.ndarray,
    mid_t_plus_h: np.ndarray,
) -> dict:
    """Same paper-style metrics with y = point-mid realized return in bp."""
    y_realized_bp = point_mid_return_bp(mid_t, mid_t_plus_h)
    return compute_benchmark_metrics(y_realized_bp, y_pred_bp)


def point_mid_return_bp(mid_t: np.ndarray, mid_t_plus_h: np.ndarray) -> np.ndarray:
    """Point-mid realized return in bp: (mid_{t+h} - mid_t) / mid_t * BP_SCALE."""
    out = np.full(mid_t.shape, np.nan, dtype=np.float64)
    valid = np.isfinite(mid_t_plus_h) & np.isfinite(mid_t) & (mid_t > 0)
    out[valid] = ((mid_t_plus_h[valid] - mid_t[valid]) / mid_t[valid]) * cst.BP_SCALE
    return out


def compute_regression_metrics(
    y_true_bp: np.ndarray,
    y_pred_bp: np.ndarray,
    *,
    mid_t: Optional[np.ndarray] = None,
    mid_t_plus_h: Optional[np.ndarray] = None,
) -> dict:
    empty = {
        "mse_bp": float("nan"),
        "mae_bp": float("nan"),
        "rmse_bp": float("nan"),
        "target_pearson_ic": float("nan"),
        "target_rank_ic": float("nan"),
        "realized_pearson_ic": float("nan"),
        "realized_rank_ic": float("nan"),
        "directional_accuracy": float("nan"),
        "n_samples": 0,
    }
    if y_true_bp.size == 0:
        return empty

    err = y_pred_bp - y_true_bp
    out = {
        "mse_bp": float(np.mean(err ** 2)),
        "mae_bp": float(np.mean(np.abs(err))),
        "rmse_bp": float(np.sqrt(np.mean(err ** 2))),
        "target_pearson_ic": _safe_pearson(y_true_bp, y_pred_bp),
        "target_rank_ic": _safe_spearman(y_true_bp, y_pred_bp),
        "directional_accuracy": float(
            np.mean(np.sign(y_true_bp) == np.sign(y_pred_bp))
        ),
        "n_samples": int(y_true_bp.size),
    }

    if mid_t is None or mid_t_plus_h is None:
        out["realized_pearson_ic"] = float("nan")
        out["realized_rank_ic"] = float("nan")
        return out

    realized_bp = point_mid_return_bp(mid_t, mid_t_plus_h)
    valid = np.isfinite(y_pred_bp) & np.isfinite(realized_bp)
    if valid.sum() < 2:
        out["realized_pearson_ic"] = float("nan")
        out["realized_rank_ic"] = float("nan")
        return out

    y_pred_v = y_pred_bp[valid]
    realized_v = realized_bp[valid]
    out["realized_pearson_ic"] = _safe_pearson(realized_v, y_pred_v)
    out["realized_rank_ic"] = _safe_spearman(realized_v, y_pred_v)
    return out


def compute_return_realization_metrics(
    pred_bp: np.ndarray,
    mid_t: np.ndarray,
    mid_t_plus_h: np.ndarray,
    threshold_bp: float,
    *,
    net_cost_per_trade_bp: float = 0.0,
    trade_notional_usd: float = PNL_TRADE_NOTIONAL_USD,
) -> dict:
    """Gross/net realization from thresholded predicted returns and *point* mids.

    Trading signal (eval only):
        +1 if pred_bp > c, -1 if pred_bp < -c, else 0.

    Gross return per sample (same as legacy classification pipeline):
        s_t * (mid_{t+h} - mid_t) / mid_t
    with mid_t = (ask_1 + bid_1) / 2 at the decision tick (global_idx).

    Net subtracts ``net_cost_per_trade_bp`` from each executed trade's
    gross return expressed in bp.
    """
    if pred_bp.size == 0:
        return {
            "threshold_bp": float(threshold_bp),
            "num_executed_trades": 0,
            "trade_coverage": 0.0,
            "mean_gross_realization_per_sample_bp": float("nan"),
            "mean_gross_realization_per_trade_bp": float("nan"),
            "mean_net_realization_per_trade_bp": float("nan"),
            "total_gross_pnl_usd": 0.0,
            "total_net_pnl_usd": 0.0,
            "win_rate": float("nan"),
            "win_rate_gross": float("nan"),
            "win_rate_net": float("nan"),
            "average_gross_pnl_per_trade_usd": 0.0,
            "n_samples": 0,
        }

    signal = pred_returns_to_signal(pred_bp, threshold_bp)

    valid = np.isfinite(mid_t_plus_h) & np.isfinite(mid_t) & (mid_t > 0)
    if not valid.any():
        return {
            "threshold_bp": float(threshold_bp),
            "num_executed_trades": 0,
            "trade_coverage": 0.0,
            "mean_gross_realization_per_sample_bp": float("nan"),
            "mean_gross_realization_per_trade_bp": float("nan"),
            "mean_net_realization_per_trade_bp": float("nan"),
            "total_gross_pnl_usd": 0.0,
            "total_net_pnl_usd": 0.0,
            "win_rate": float("nan"),
            "win_rate_gross": float("nan"),
            "win_rate_net": float("nan"),
            "average_gross_pnl_per_trade_usd": 0.0,
            "n_samples": 0,
        }

    s_v = signal[valid].astype(np.int8)
    mid_t_v = mid_t[valid]
    mid_h_v = mid_t_plus_h[valid]

    gross_returns_frac = s_v.astype(np.float64) * ((mid_h_v - mid_t_v) / mid_t_v)
    trade_mask = s_v != 0
    gross_trades_frac = gross_returns_frac[trade_mask]
    gross_trades_bp = gross_trades_frac * cst.BP_SCALE
    net_trades_bp = gross_trades_bp - float(net_cost_per_trade_bp)
    net_trades_frac = net_trades_bp / cst.BP_SCALE
    trade_pnl_usd = trade_notional_usd * gross_trades_frac
    net_pnl_usd = trade_notional_usd * net_trades_frac

    return {
        "threshold_bp": float(threshold_bp),
        "num_executed_trades": int(gross_trades_frac.size),
        "trade_coverage": float(trade_mask.mean()),
        "mean_gross_realization_per_sample_bp": float(np.mean(gross_returns_frac) * cst.BP_SCALE),
        "mean_gross_realization_per_trade_bp": (
            float(np.mean(gross_trades_bp)) if gross_trades_bp.size > 0 else float("nan")
        ),
        "mean_net_realization_per_trade_bp": (
            float(np.mean(net_trades_bp)) if net_trades_bp.size > 0 else float("nan")
        ),
        "total_gross_pnl_usd": float(np.sum(trade_pnl_usd)),
        "total_net_pnl_usd": float(np.sum(net_pnl_usd)),
        "average_gross_pnl_per_trade_usd": (
            float(np.mean(trade_pnl_usd)) if trade_pnl_usd.size > 0 else 0.0
        ),
        "win_rate": (
            float(np.mean(trade_pnl_usd > 0)) if trade_pnl_usd.size > 0 else float("nan")
        ),
        "win_rate_gross": (
            float(np.mean(gross_trades_bp > 0)) if gross_trades_bp.size > 0 else float("nan")
        ),
        "win_rate_net": (
            float(np.mean(net_trades_bp > 0)) if net_trades_bp.size > 0 else float("nan")
        ),
        "n_samples": int(s_v.size),
    }


def compute_derived_classification_metrics(
    y_true_bp: np.ndarray,
    y_pred_bp: np.ndarray,
    threshold_bp: float,
) -> dict:
    """Bucket continuous returns into classes with the same ±c rule."""
    y_true_cls = returns_to_class_labels(y_true_bp, threshold_bp)
    y_pred_cls = returns_to_class_labels(y_pred_bp, threshold_bp)
    cls = compute_classification_metrics(y_true_cls, y_pred_cls)
    cls["threshold_bp"] = float(threshold_bp)
    return cls


def build_threshold_list(
    fixed_thresholds_bp: Iterable[float],
    *,
    use_fold_alpha: bool,
    fold_alpha_bp: Optional[float] = None,
) -> list[tuple[str, float]]:
    """Return (label, c_bp) pairs for eval sweeps."""
    out: list[tuple[str, float]] = []
    seen: set[float] = set()
    for c in fixed_thresholds_bp:
        c = float(c)
        if c not in seen:
            out.append((f"fixed_{c:g}bp", c))
            seen.add(c)
    if use_fold_alpha and fold_alpha_bp is not None and np.isfinite(fold_alpha_bp):
        c = float(fold_alpha_bp)
        if c not in seen:
            out.append(("fold_alpha", c))
            seen.add(c)
    return out


def compute_all_regression_metrics(
    df: pd.DataFrame,
    *,
    mid_t_plus_h: np.ndarray,
    fixed_thresholds_bp: Iterable[float],
    use_fold_alpha: bool = True,
    fold_alpha_bp: Optional[float] = None,
    net_cost_per_trade_bp: float = 0.0,
    true_col: str = "true_return_bp",
    pred_col: str = "pred_return_bp",
    mid_col: str = "mid_price",
    trade_notional_usd: float = PNL_TRADE_NOTIONAL_USD,
) -> dict:
    y_true = df[true_col].to_numpy(dtype=np.float64)
    y_pred = df[pred_col].to_numpy(dtype=np.float64)
    mid_t = df[mid_col].to_numpy(dtype=np.float64)

    thresholds = build_threshold_list(
        fixed_thresholds_bp,
        use_fold_alpha=use_fold_alpha,
        fold_alpha_bp=fold_alpha_bp,
    )

    realization_by_threshold = {}
    derived_classification_by_threshold = {}
    for label, c_bp in thresholds:
        realization_by_threshold[label] = compute_return_realization_metrics(
            y_pred,
            mid_t,
            mid_t_plus_h,
            c_bp,
            net_cost_per_trade_bp=net_cost_per_trade_bp,
            trade_notional_usd=trade_notional_usd,
        )
        derived_classification_by_threshold[label] = compute_derived_classification_metrics(
            y_true, y_pred, c_bp
        )

    return {
        "regression": compute_regression_metrics(
            y_true,
            y_pred,
            mid_t=mid_t,
            mid_t_plus_h=mid_t_plus_h,
        ),
        "realization_by_threshold": realization_by_threshold,
        "derived_classification_by_threshold": derived_classification_by_threshold,
    }


def metrics_to_long_rows_regression(
    metrics: dict,
    base_keys: Optional[dict] = None,
) -> list[dict]:
    base_keys = dict(base_keys or {})
    rows: list[dict] = []
    reg = metrics["regression"]
    for k, v in reg.items():
        rows.append({**base_keys, "metric": f"regression_{k}", "value": float(v)})

    for thresh_label, real in metrics.get("realization_by_threshold", {}).items():
        for k, v in real.items():
            rows.append({
                **base_keys,
                "metric": f"realization_{thresh_label}_{k}",
                "value": float(v) if v is not None else float("nan"),
            })

    for thresh_label, cls in metrics.get("derived_classification_by_threshold", {}).items():
        for k in ("accuracy", "macro_precision", "macro_recall", "macro_f1"):
            rows.append({
                **base_keys,
                "metric": f"derived_cls_{thresh_label}_{k}",
                "value": float(cls[k]),
            })
    return rows


def is_regression_forecast_df(df: pd.DataFrame) -> bool:
    return "true_return_bp" in df.columns and "pred_return_bp" in df.columns


def metrics_to_long_rows(
    metrics: dict,
    base_keys: Optional[dict] = None,
) -> list[dict]:
    """Flatten a metrics dict produced by `compute_all_metrics` into a
    list of long-form rows for parquet storage. Each row carries
    `base_keys` (e.g. {"fold_idx": 7, "regime_kind": "vol_quartile",
    "regime_value": 2, "side": "model"}) so a single parquet can hold
    per-fold AND per-regime breakdowns side by side.
    """
    base_keys = dict(base_keys or {})
    rows: list[dict] = []
    cls = metrics["classification"]
    real = metrics["realization"]
    dreal = metrics.get("directional_realization", {})

    flat_cls = {
        "accuracy": cls["accuracy"],
        "macro_precision": cls["macro_precision"],
        "macro_recall": cls["macro_recall"],
        "macro_f1": cls["macro_f1"],
        "n_samples": float(cls["n_samples"]),
    }
    for cname, sub in cls["per_class"].items():
        for metric_name, val in sub.items():
            flat_cls[f"{cname}_{metric_name.replace('-score', '')}"] = float(val)

    flat_real = {f"realization_{k}": float(v) if v is not None else float("nan")
                 for k, v in real.items()}

    flat_dreal = {
        f"directional_{k}": float(v) if v is not None else float("nan")
        for k, v in (dreal or {}).items()
    }

    for k, v in {**flat_cls, **flat_real, **flat_dreal}.items():
        rows.append({**base_keys, "metric": k, "value": float(v)})
    return rows
