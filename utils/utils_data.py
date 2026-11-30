"""Data utilities used by the BTC preprocessing pipeline.

After the strip this module only contains the two helpers that are
actually used downstream:
    - z_score_orderbook: fold-aware z-scoring of LOB price/size columns.
    - labeling: smoothed mid-price percentage-change labelling, returning
      {0=up, 1=stationary, 2=down} per row.

Originally also contained LOBSTER message-stream helpers
(normalize_messages, one_hot_encoding_type, tanh_encoding_type,
to_sparse_representation, reset_indexes, unnormalize). They were removed
together with preprocessing/lobster.py and preprocessing/fi_2010.py.
"""

import numpy as np

import constants as cst


def z_score_orderbook(data, mean_size=None, mean_prices=None, std_size=None, std_prices=None):
    """Z-normalize an orderbook DataFrame in place.

    Columns are expected to alternate (price, size, price, size, ...).
    If means/stds are not provided they are computed from `data` (use this
    on the training fold only, then pass the returned stats into the
    val/test calls to avoid leakage).
    """
    if (mean_size is None) or (std_size is None):
        mean_size = data.iloc[:, 1::2].stack().mean()
        std_size = data.iloc[:, 1::2].stack().std()

    if (mean_prices is None) or (std_prices is None):
        mean_prices = data.iloc[:, 0::2].stack().mean()
        std_prices = data.iloc[:, 0::2].stack().std()

    price_cols = data.columns[0::2]
    size_cols = data.columns[1::2]

    for col in size_cols:
        data[col] = data[col].astype("float64")
        data[col] = (data[col] - mean_size) / std_size

    for col in price_cols:
        data[col] = data[col].astype("float64")
        data[col] = (data[col] - mean_prices) / std_prices

    if data.isnull().values.any():
        raise ValueError("data contains null value")

    return data, mean_size, mean_prices, std_size, std_prices


def labeling(X, len, h):
    """Smoothed-midprice percentage-change labelling.

    X: 2-D array whose first column is best ask price and third column is
       best bid price (LOBSTER/Tardis-style ordering).
    len: smoothing window length applied to past and future mid-prices.
    h:   prediction horizon (offset between past-window and future-window).

    Returns an int array of {0=up, 1=stationary, 2=down} of length
    X.shape[0] - h. The threshold alpha is the mean of |percentage_change|,
    computed over the same array (so it is fold-local, like the z-score).

    NOTE: this legacy single-mode labelling keeps the PAST-smoothed base
    (prev smoothed mid vs future smoothed mid) for bit-for-bit
    reproducibility of the original pipeline. The walk-forward regression
    target (`compute_pct_change`) deliberately diverges: it uses the point
    mid at the decision tick as the base (future-only smoothing).
    """
    assert len > 0, "Length must be greater than 0"
    assert h > 0, "Horizon must be greater than 0"

    # If the smoothing window is wider than the horizon we shrink it to h
    # so past- and future-windows do not overlap.
    if h < len:
        len = h

    previous_ask_prices = np.lib.stride_tricks.sliding_window_view(X[:, 0], window_shape=len)[:-h]
    previous_bid_prices = np.lib.stride_tricks.sliding_window_view(X[:, 2], window_shape=len)[:-h]
    future_ask_prices = np.lib.stride_tricks.sliding_window_view(X[:, 0], window_shape=len)[h:]
    future_bid_prices = np.lib.stride_tricks.sliding_window_view(X[:, 2], window_shape=len)[h:]

    previous_mid_prices = (previous_ask_prices + previous_bid_prices) / 2
    future_mid_prices = (future_ask_prices + future_bid_prices) / 2

    previous_mid_prices = np.mean(previous_mid_prices, axis=1)
    future_mid_prices = np.mean(future_mid_prices, axis=1)

    percentage_change = (future_mid_prices - previous_mid_prices) / previous_mid_prices

    # alpha = mean absolute percentage change over the fold.
    # (Alternative formulation, kept for reference: half this value, or
    # mean spread / mean mid-price for a transaction-cost-aware threshold.)
    alpha = np.abs(percentage_change).mean()

    print(f"Alpha: {alpha}")
    labels = np.where(percentage_change < -alpha, 2, np.where(percentage_change > alpha, 0, 1))
    print(f"Number of labels: {np.unique(labels, return_counts=True)}")
    print(f"Percentage of labels: {np.unique(labels, return_counts=True)[1] / labels.shape[0]}")
    return labels


def compute_pct_change(X, len_smooth, h):
    """Future-only smoothed midprice signed percentage change.

    Target: (mean(mid over [t+h-L+1, t+h]) - mid_t) / mid_t, where t is the
    decision tick and L = min(len_smooth, h). The future window is smoothed
    to reduce bid-ask-bounce noise, but the base is the POINT mid at the
    decision tick — unlike the legacy `labeling()` math, no past smoothing
    window enters the target. (A past-smoothed base injects the component
    mid_t - prev_smooth_mean, which is fully known at decision time; a model
    trained on it earns inflated correlation vs training labels that never
    materializes against realized point returns.)

    Used by the walk-forward pipeline so the alpha threshold can be fit
    per-fold (on the training slice only) and applied to that fold's
    val + test slices without leakage.

    X: 2-D array whose first column is best ask price and third column is
       best bid price (LOBSTER/Tardis-style ordering).
    len_smooth: smoothing window length applied to the future mid-prices.
        ``1`` is the raw point return (mid_{t+h} - mid_t) / mid_t.
    h:          prediction horizon (in rows/ticks).

    Indexing contract (unchanged from the legacy implementation so
    `label_window_offset()` and all fold-slicing code keep working):
    row k of the output is anchored on decision tick t = k + L - 1, and the
    output has X.shape[0] - L + 1 - h rows. To row-align with X you
    typically pad with +inf at the end.
    """
    assert len_smooth > 0, "Length must be greater than 0"
    assert h > 0, "Horizon must be greater than 0"

    if h < len_smooth:
        len_smooth = h

    mid = (X[:, 0] + X[:, 2]) / 2

    # Row k: future window = mid[k+h : k+h+L], i.e. [t+h-L+1, t+h] for
    # decision tick t = k + L - 1. For h >= L the window is strictly in the
    # future (starts at t+h-L+1 >= t+1); for h < L the shrink above gives
    # exactly [t+1, t+h].
    fut_mid = np.mean(
        np.lib.stride_tricks.sliding_window_view(mid, window_shape=len_smooth)[h:],
        axis=1,
    )

    # Point mid at the decision tick of each row (last row of the legacy
    # lookback window), aligned with fut_mid.
    mid_t = mid[len_smooth - 1 : len_smooth - 1 + fut_mid.shape[0]]
    return (fut_mid - mid_t) / mid_t


def build_pct_change_matrix(book_raw, len_smooth, horizons=None):
    """Row-aligned pct_change array, one column per horizon.

    Same layout as the ``pct_change.npy`` artifact: shape ``(N, H)``,
    tail rows padded with ``+inf``. ``book_raw`` must have best ask in
    column 0 and best bid in column 2 (the leading LOB block of
    ``full_raw.npy``).
    """
    if horizons is None:
        horizons = cst.HORIZONS
    n_rows = int(book_raw.shape[0])
    out = np.full((n_rows, len(horizons)), np.inf, dtype=np.float64)
    for i, h in enumerate(horizons):
        pct_h = compute_pct_change(book_raw, len_smooth, h)
        out[: pct_h.shape[0], i] = pct_h
    return out


def compute_per_level_ofi(X: np.ndarray, n_levels: int) -> np.ndarray:
    """Per-level Order Flow Imbalance (Cont et al.) from consecutive snapshots.

    Column layout of X (Tardis/LOBSTER style), for 0-based level l:
        ask price = X[:, 4l]     ask size = X[:, 4l+1]
        bid price = X[:, 4l+2]   bid size = X[:, 4l+3]

    Bid-side contribution at row t (vs row t-1):
        +bid_v(t)               if the bid price rose (new demand at a
                                better price; queue size at the new level)
        bid_v(t) - bid_v(t-1)   if unchanged (net add/cancel at the level)
        -bid_v(t-1)             if it fell (the old queue was consumed or
                                cancelled)
    Ask-side contribution is symmetric with signs flipped (a falling ask
    adds selling pressure):
        +ask_v(t)               if the ask price fell
        ask_v(t) - ask_v(t-1)   if unchanged
        -ask_v(t-1)             if it rose

        OFI_l(t) = bid_contribution - ask_contribution

    Positive OFI = net buying pressure at that level. Causal by
    construction: row t uses only rows t-1 and t. Row 0 has no previous
    snapshot and is set to 0.

    Returns a float64 array of shape (X.shape[0], n_levels).
    """
    n = X.shape[0]
    out = np.zeros((n, n_levels), dtype=np.float64)
    if n < 2:
        return out
    for lvl in range(n_levels):
        ask_p = X[:, 4 * lvl].astype(np.float64)
        ask_v = X[:, 4 * lvl + 1].astype(np.float64)
        bid_p = X[:, 4 * lvl + 2].astype(np.float64)
        bid_v = X[:, 4 * lvl + 3].astype(np.float64)

        bid_up = bid_p[1:] > bid_p[:-1]
        bid_dn = bid_p[1:] < bid_p[:-1]
        bid_c = np.where(
            bid_up, bid_v[1:], np.where(bid_dn, -bid_v[:-1], bid_v[1:] - bid_v[:-1])
        )

        ask_dn = ask_p[1:] < ask_p[:-1]
        ask_up = ask_p[1:] > ask_p[:-1]
        ask_c = np.where(
            ask_dn, ask_v[1:], np.where(ask_up, -ask_v[:-1], ask_v[1:] - ask_v[:-1])
        )

        out[1:, lvl] = bid_c - ask_c
    return out


def signed_log1p(x: np.ndarray) -> np.ndarray:
    """sign(x) * log1p(|x|): symmetric heavy-tail compression.

    Used to tame flow features (e.g. OFI in coins) whose raw distribution
    has fat tails; the fold-local per-column z-score is applied on top of
    this at training time.
    """
    x = np.asarray(x, dtype=np.float64)
    return np.sign(x) * np.log1p(np.abs(x))


def label_window_offset(seq_size: int, len_smooth: int, horizon: int) -> int:
    """Row offset so Dataset pairs x[i:i+seq_size] with the label at the
    window's decision tick (last row of the input window).

    pct_change[k] is anchored on decision tick t = k + len - 1 (the last
    row of the legacy lookback window; compute_pct_change keeps this
    indexing contract even though the target base is now the point mid at
    t). For a window ending at tick i + seq_size - 1, the matching label
    row is k = i + seq_size - len, i.e. y[i] should come from pct_change
    at index i + label_window_offset with label_window_offset =
    seq_size - len.
    """
    return seq_size - min(len_smooth, horizon)


def pct_change_to_bp(pct_change: np.ndarray) -> np.ndarray:
    """Convert fractional smoothed returns to basis points."""
    return np.asarray(pct_change, dtype=np.float64) * cst.BP_SCALE


def fit_return_target_stats(y_bp: np.ndarray) -> dict:
    """Mean/std of training targets in bp (finite values only)."""
    valid = y_bp[np.isfinite(y_bp)]
    if valid.size == 0:
        raise ValueError("No finite return targets in training slice")
    std = float(np.std(valid))
    if std < 1e-12:
        std = 1.0
    return {"mean_bp": float(np.mean(valid)), "std_bp": std}


def normalize_returns_bp(y_bp: np.ndarray, mean_bp: float, std_bp: float) -> np.ndarray:
    out = np.asarray(y_bp, dtype=np.float64).copy()
    valid = np.isfinite(out)
    out[valid] = (out[valid] - mean_bp) / std_bp
    return out


def denormalize_returns_bp(y_norm: np.ndarray, mean_bp: float, std_bp: float) -> np.ndarray:
    return np.asarray(y_norm, dtype=np.float64) * std_bp + mean_bp


def alpha_bp_from_train_pct(train_pct_finite: np.ndarray) -> float:
    """Fold-local threshold in bp (mean |pct_change| on train), matching
    the old classification alpha but in basis points."""
    return float(np.abs(train_pct_finite).mean() * cst.BP_SCALE)


def returns_to_class_labels(returns_bp: np.ndarray, threshold_bp: float) -> np.ndarray:
    """Map continuous returns to {0=up, 1=stationary, 2=down} using ±threshold_bp."""
    return np.where(
        returns_bp < -threshold_bp,
        2,
        np.where(returns_bp > threshold_bp, 0, 1),
    ).astype(np.int64)


def pred_returns_to_signal(pred_bp: np.ndarray, threshold_bp: float) -> np.ndarray:
    """Trading signal: +1 / -1 / 0 from predicted return and threshold c (bp)."""
    return np.where(
        pred_bp < -threshold_bp,
        -1,
        np.where(pred_bp > threshold_bp, 1, 0),
    ).astype(np.int8)


def threshold_pct_change(pct_change, alpha):
    """Apply the {0=up, 1=stationary, 2=down} threshold to a pct_change array.

    Provided as a sibling helper so the fold runner can compute alpha on
    the training slice and apply it to the same-fold val/test slices
    consistently with `labeling()`'s semantics.
    """
    return np.where(pct_change < -alpha, 2, np.where(pct_change > alpha, 0, 1)).astype(np.int64)
