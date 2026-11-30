"""Walk-forward (rolling) train/val/test splitting for time-series LOB data.

This module is the heart of the Phase 2 pipeline. It is intentionally
free of PyTorch / Lightning dependencies so it can be unit-tested on a
laptop in milliseconds and reused outside the training loop (e.g. by
the eval script and any future backtester).

Design contract (mirrors the LSTM-pipeline `effective_date` cutoff
discipline):
    - Folds are defined by a strictly monotonic timestamp array `ts`.
    - For every fold, the val window starts where the train window ends,
      and the test window starts where the val window ends. No row of
      `ts` is ever in both the train and the test window of the same
      fold (or any earlier fold's test window vs. this fold's train).
    - The default `step_seconds == test_seconds` produces a *contiguous*
      OOS prediction track over the full dataset, with neither gaps nor
      overlap between consecutive folds' test windows.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Iterator, Optional

import numpy as np


# ---------------------------------------------------------------------
# Fold-local z-score
# ---------------------------------------------------------------------


@dataclass(frozen=True)
class ZScoreStats:
    """Sufficient statistics for orderbook z-scoring.

    Separate (mean, std) pairs for prices (columns 0::2 of the book block)
    and sizes (columns 1::2 of the book block), matching the existing
    `z_score_orderbook` semantics in utils/utils_data.py but as plain
    floats instead of mutating a DataFrame.

    Feature columns appended AFTER the book block (e.g. per-level OFI)
    do not follow the price/size interleave, so they get plain per-column
    (mean, std) pairs instead:
        n_book_cols: width of the leading book block. Columns >= this are
                     "extra" features. -1 (legacy) means the whole array
                     is the book block.
        extra_mean / extra_std: per-column stats for the extra columns,
                     in column order.
    """

    mean_price: float
    std_price: float
    mean_size: float
    std_size: float
    n_book_cols: int = -1
    extra_mean: tuple = ()
    extra_std: tuple = ()

    def to_dict(self) -> dict:
        return asdict(self)


def fit_z_score(arr: np.ndarray, n_book_cols: Optional[int] = None) -> ZScoreStats:
    """Fit z-score stats on a fold's training slice.

    arr: shape (N, n_book_cols + n_extra). The leading book block
    alternates (price, size, ...); any columns after it are per-column
    z-scored features (e.g. OFI). n_book_cols=None treats the whole array
    as the book block (legacy 40-column artifacts).

    Returns plain floats (not numpy scalars) so the result is
    JSON-serializable for the per-fold meta files.
    """
    if arr.ndim != 2:
        raise ValueError(f"fit_z_score expected 2-D array; got {arr.shape}")
    if n_book_cols is None:
        n_book_cols = arr.shape[1]
    if n_book_cols % 2 != 0 or n_book_cols <= 0 or n_book_cols > arr.shape[1]:
        raise ValueError(
            f"fit_z_score: n_book_cols={n_book_cols} invalid for shape {arr.shape}"
        )
    book = arr[:, :n_book_cols]
    prices = book[:, 0::2]
    sizes = book[:, 1::2]

    extras = arr[:, n_book_cols:]
    extra_mean = tuple(float(m) for m in extras.mean(axis=0)) if extras.size else ()
    if extras.size:
        # Floor degenerate stds (a constant extra column in a tiny fold
        # window) to 1.0 so apply_z_score just centers such columns.
        stds = extras.std(axis=0, ddof=1)
        extra_std = tuple(float(s) if s > 1e-12 else 1.0 for s in stds)
    else:
        extra_std = ()

    return ZScoreStats(
        mean_price=float(prices.mean()),
        std_price=float(prices.std(ddof=1)),
        mean_size=float(sizes.mean()),
        std_size=float(sizes.std(ddof=1)),
        n_book_cols=int(n_book_cols),
        extra_mean=extra_mean,
        extra_std=extra_std,
    )


def apply_z_score(arr: np.ndarray, stats: ZScoreStats) -> np.ndarray:
    """Apply z-score stats to an array (typically the train+val+test slice
    of one fold). Does NOT mutate `arr`."""
    if stats.std_price <= 0 or stats.std_size <= 0:
        raise ValueError(
            f"Degenerate z-score stats: std_price={stats.std_price}, "
            f"std_size={stats.std_size}. The training slice is constant or "
            f"empty."
        )
    n_book = stats.n_book_cols if stats.n_book_cols > 0 else arr.shape[1]
    n_extra = len(stats.extra_mean)
    if n_book + n_extra != arr.shape[1]:
        raise ValueError(
            f"apply_z_score: stats cover {n_book}+{n_extra} columns but "
            f"array has {arr.shape[1]}"
        )
    out = arr.astype(np.float64, copy=True)
    out[:, 0:n_book:2] = (out[:, 0:n_book:2] - stats.mean_price) / stats.std_price
    out[:, 1:n_book:2] = (out[:, 1:n_book:2] - stats.mean_size) / stats.std_size
    if n_extra:
        mean = np.asarray(stats.extra_mean, dtype=np.float64)
        std = np.asarray(stats.extra_std, dtype=np.float64)
        out[:, n_book:] = (out[:, n_book:] - mean) / std
    return out


# ---------------------------------------------------------------------
# Walk-forward splitter
# ---------------------------------------------------------------------


@dataclass(frozen=True)
class Fold:
    """One walk-forward fold.

    Indices are into the row-axis of `full_raw.npy` (and equivalently
    `ts.npy` and `pct_change.npy`). Half-open intervals throughout:
        train: [train_start, train_end)
        val:   [train_end,   val_end)
        test:  [val_end,     test_end)

    Timestamps are int64 nanoseconds since epoch (the convention used
    when saving `ts.npy`).
    """

    idx: int
    train_start: int
    train_end: int
    val_end: int
    test_end: int
    train_start_ts: int
    train_end_ts: int
    val_end_ts: int
    test_end_ts: int

    @property
    def n_train(self) -> int:
        return self.train_end - self.train_start

    @property
    def n_val(self) -> int:
        return self.val_end - self.train_end

    @property
    def n_test(self) -> int:
        return self.test_end - self.val_end

    def to_dict(self) -> dict:
        return asdict(self)


class WalkForwardSplitter:
    """Yields `Fold` objects sliding forward over a timestamp array.

    Time arithmetic is done in int64 nanoseconds for exactness. The
    constructor accepts windows in *seconds* (floats) for ergonomic
    config exposure.

    Args:
        ts:            int64 nanosecond timestamps, sorted ascending.
        train_seconds: length of the training window, in seconds.
        val_seconds:   length of the validation window, in seconds.
        test_seconds:  length of the test window, in seconds.
        step_seconds:  how far each subsequent fold slides forward, in
                       seconds. Set equal to `test_seconds` (default
                       behaviour, achieved by passing the same value)
                       for contiguous OOS coverage.
        min_train_rows: skip folds whose train window contains fewer
                        than this many rows. Typical value:
                        `seq_size + max(horizon) + 1`.
        min_test_rows:  skip folds whose test window contains fewer
                        than this many rows.
    """

    def __init__(
        self,
        ts: np.ndarray,
        train_seconds: float,
        val_seconds: float,
        test_seconds: float,
        step_seconds: float,
        min_train_rows: int = 1,
        min_test_rows: int = 1,
    ):
        if ts.ndim != 1:
            raise ValueError(f"ts must be 1-D, got shape {ts.shape}")
        if ts.dtype.kind not in ("i", "u"):
            raise ValueError(
                f"ts must be integer nanoseconds, got dtype {ts.dtype}"
            )
        if ts.size < 2:
            raise ValueError("ts must contain at least 2 timestamps")
        # Cheap monotonicity check on a sample of points; full check is O(N)
        # and unnecessary at every construction.
        if not (ts[-1] >= ts[0]):
            raise ValueError("ts must be sorted ascending")

        self.ts = ts
        self.train_ns = int(train_seconds * 1e9)
        self.val_ns = int(val_seconds * 1e9)
        self.test_ns = int(test_seconds * 1e9)
        self.step_ns = int(step_seconds * 1e9)
        self.min_train_rows = int(min_train_rows)
        self.min_test_rows = int(min_test_rows)

        for name, value in [
            ("train_seconds", train_seconds),
            ("val_seconds", val_seconds),
            ("test_seconds", test_seconds),
            ("step_seconds", step_seconds),
        ]:
            if value <= 0:
                raise ValueError(f"{name} must be > 0, got {value}")

        # Materialize once and cache; the cost is tiny (one __iter__ pass)
        # and makes len()/indexing cheap.
        self._folds: Optional[list[Fold]] = None

    def _generate(self) -> Iterator[Fold]:
        ts = self.ts
        t0 = int(ts[0])
        t_end = int(ts[-1])

        emitted = 0
        train_start_ts = t0
        while True:
            train_end_ts = train_start_ts + self.train_ns
            val_end_ts = train_end_ts + self.val_ns
            test_end_ts = val_end_ts + self.test_ns

            # Stop when the test window would extend past the data.
            if test_end_ts > t_end:
                break

            train_start = int(np.searchsorted(ts, train_start_ts, side="left"))
            train_end = int(np.searchsorted(ts, train_end_ts, side="left"))
            val_end = int(np.searchsorted(ts, val_end_ts, side="left"))
            test_end = int(np.searchsorted(ts, test_end_ts, side="left"))

            n_train = train_end - train_start
            n_test = test_end - val_end

            if n_train >= self.min_train_rows and n_test >= self.min_test_rows:
                yield Fold(
                    idx=emitted,
                    train_start=train_start,
                    train_end=train_end,
                    val_end=val_end,
                    test_end=test_end,
                    train_start_ts=train_start_ts,
                    train_end_ts=train_end_ts,
                    val_end_ts=val_end_ts,
                    test_end_ts=test_end_ts,
                )
                emitted += 1

            train_start_ts += self.step_ns

    def _materialize(self) -> list[Fold]:
        if self._folds is None:
            self._folds = list(self._generate())
        return self._folds

    def __iter__(self) -> Iterator[Fold]:
        return iter(self._materialize())

    def __len__(self) -> int:
        return len(self._materialize())

    def __getitem__(self, idx) -> Fold:
        return self._materialize()[idx]

    def summary(self) -> dict:
        """Compact dict for logging at the start of a walk-forward run."""
        folds = self._materialize()
        if not folds:
            return {"n_folds": 0}
        return {
            "n_folds": len(folds),
            "first_train_start_ts": folds[0].train_start_ts,
            "last_test_end_ts": folds[-1].test_end_ts,
            "median_n_train": int(np.median([f.n_train for f in folds])),
            "median_n_val": int(np.median([f.n_val for f in folds])),
            "median_n_test": int(np.median([f.n_test for f in folds])),
            "train_seconds": self.train_ns / 1e9,
            "val_seconds": self.val_ns / 1e9,
            "test_seconds": self.test_ns / 1e9,
            "step_seconds": self.step_ns / 1e9,
        }
