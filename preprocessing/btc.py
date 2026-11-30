import os
from utils.utils_data import (
    z_score_orderbook,
    labeling,
    compute_pct_change,
    compute_per_level_ofi,
    label_window_offset,
    signed_log1p,
)
import pandas as pd
import numpy as np
import torch
import constants as cst
from constants import SamplingType
import kagglehub


def btc_load(path, len_smooth, h, seq_size):
    data = np.load(path)

    if h not in cst.HORIZONS:
        raise ValueError(f"Unsupported horizon {h}. Available: {cst.HORIZONS}")

    num_feature_cols = cst.N_LOB_LEVELS * 4
    label_col = num_feature_cols + cst.HORIZONS.index(h)

    offset = label_window_offset(seq_size, len_smooth, h)
    labels = data[offset:, label_col]
    labels = labels[np.isfinite(labels)]
    labels = torch.from_numpy(labels).long()

    inputs = torch.from_numpy(data[:, :num_feature_cols]).float()
    return inputs, labels


class BTCDataBuilder:
    def __init__(
        self,
        data_dir,
        date_trading_days,
        split_rates,
        sampling_type,
        sampling_time,
        source="tardis",
        local_binance_dir="",
        local_binance_symbol="BTCUSDT",
    ):
        self.n_lob_levels = cst.N_LOB_LEVELS
        self.data_dir = data_dir
        self.date_trading_days = date_trading_days
        self.split_rates = split_rates
        
        self.sampling_type = sampling_type
        self.sampling_time = sampling_time
        self.source = source
        self.local_binance_dir = local_binance_dir
        self.local_binance_symbol = local_binance_symbol


    def prepare_save_datasets(self):
        """Single-mode preprocessing: produces train.npy / val.npy / test.npy
        using the static 80/10/10 day split. Untouched in Phase 2."""

        save_dir = self._ensure_daily_csvs_dir()

        self.dataframes = []
        self._prepare_dataframes(save_dir)

        path_where_to_save = "{}/{}".format(
            self.data_dir,
            "BTC",
        )
        train_input = self.dataframes[0].values
        val_input = self.dataframes[1].values
        test_input = self.dataframes[2].values
        self.train_set = np.concatenate([train_input, self.train_labels_horizons.values], axis=1)
        self.val_set = np.concatenate([val_input, self.val_labels_horizons.values], axis=1)
        self.test_set = np.concatenate([test_input, self.test_labels_horizons.values], axis=1)
        self._save(path_where_to_save)


    def prepare_save_walkforward(self):
        """Walk-forward preprocessing: produces three aligned artifacts under
        `${data_dir}/BTC/`:

            full_raw.npy   shape (N, 4*N_LOB_LEVELS + N_LOB_LEVELS), float64,
                           UN-normalized. The leading 4*N_LOB_LEVELS columns
                           are the raw book (price/size interleave); the
                           trailing N_LOB_LEVELS columns are per-level OFI
                           (signed-log1p compressed, causal snapshot diffs;
                           see utils_data.compute_per_level_ofi). Z-scoring
                           is deliberately deferred to fold time (see
                           preprocessing/walkforward.fit_z_score) so future
                           stats never leak into past folds.

            pct_change.npy shape (N, len(HORIZONS)), float64. Column i is
                           the future-only smoothed return for horizon
                           HORIZONS[i]: (mean future mid - point mid at
                           the decision tick) / point mid, padded with
                           +inf for the tail rows of each column. The {0,1,2}
                           thresholding is deliberately NOT applied here;
                           the fold runner fits alpha per fold and
                           applies it via threshold_pct_change().

            ts.npy         shape (N,), int64 nanoseconds since epoch.
                           Used by WalkForwardSplitter to convert time
                           windows into row index ranges.

        The single-mode artifacts (train.npy/val.npy/test.npy) are NOT
        produced by this method, so single-mode and walk-forward can
        coexist on disk and you can flip between them via
        `experiment.mode`.
        """

        save_dir = self._ensure_daily_csvs_dir()

        full_df, ts_ns = self._load_concatenated_dataframe(save_dir)

        path_where_to_save = "{}/{}".format(self.data_dir, "BTC")

        # book_raw: drop the timestamp column, keep the raw book columns
        book_raw = full_df.drop(columns=["timestamp"]).values.astype(np.float64)

        # Per-level OFI from consecutive snapshots (causal: row t uses rows
        # t-1 and t only; row 0 is 0). signed_log1p compresses the fat
        # tails so the fold-local per-column z-score behaves.
        ofi = signed_log1p(compute_per_level_ofi(book_raw, cst.N_LOB_LEVELS))
        print(
            f"  OFI features: {ofi.shape[1]} levels, "
            f"mean|ofi|={np.abs(ofi).mean():.4f} (signed-log1p units)"
        )

        # full_raw = raw book block + OFI block. Downstream consumers that
        # need book prices (mid, labels) index columns 0/2, which stay put;
        # the model reads full_raw.shape[1] and picks up the extra features
        # automatically.
        full_raw = np.concatenate([book_raw, ofi], axis=1)

        # pct_change per horizon. Padding with +inf keeps each column
        # row-aligned with full_raw so a row index `i` indexes consistently
        # across full_raw[i], pct_change[i, :], and ts[i].
        n_rows = full_raw.shape[0]
        pct_change = np.full((n_rows, len(cst.HORIZONS)), np.inf, dtype=np.float64)
        for i, h in enumerate(cst.HORIZONS):
            pct_h = compute_pct_change(book_raw, cst.LEN_SMOOTH, h)
            pct_change[: pct_h.shape[0], i] = pct_h
            print(f"  pct_change h={h}: {pct_h.shape[0]} rows, "
                  f"min={pct_h.min():.6e}, max={pct_h.max():.6e}, "
                  f"mean|pct|={np.abs(pct_h).mean():.6e}")

        np.save(os.path.join(path_where_to_save, "full_raw.npy"), full_raw)
        np.save(os.path.join(path_where_to_save, "pct_change.npy"), pct_change)
        np.save(os.path.join(path_where_to_save, "ts.npy"), ts_ns)

        print(
            f"Walk-forward artifacts saved under {path_where_to_save}:\n"
            f"  full_raw.npy   shape={full_raw.shape}  dtype={full_raw.dtype}\n"
            f"  pct_change.npy shape={pct_change.shape}  dtype={pct_change.dtype}\n"
            f"  ts.npy         shape={ts_ns.shape}  dtype={ts_ns.dtype}  "
            f"span={pd.to_datetime(ts_ns[0])} .. {pd.to_datetime(ts_ns[-1])}"
        )


    def _ensure_daily_csvs_dir(self):
        """Common setup for both modes: make sure the daily-CSV directory
        exists and is populated. Returns the absolute path."""
        save_dir = "{}/{}/{}_{}_{}".format(
            self.data_dir,
            "BTC",
            "BTC",
            self.date_trading_days[0],
            self.date_trading_days[1],
        )
        os.makedirs(save_dir, exist_ok=True)
        if len(os.listdir(save_dir)) == 0:
            if self.source == "tardis":
                self._build_daily_csvs_from_kaggle(save_dir)
            elif self.source == "local_binance_parquet":
                self._build_daily_csvs_from_local_binance(save_dir)
            else:
                raise ValueError(f"Unknown BTC source: {self.source}")
        return save_dir


    def _load_concatenated_dataframe(self, path):
        """Read every daily orderbook CSV under `path` and return a single
        DataFrame plus the corresponding int64-ns timestamp array.

        Mirrors `_create_dataframes_splitted` but without the 80/10/10
        day-bucketing and without dropping the timestamp column.
        """
        COLUMNS_NAMES = {"orderbook": self._btc_csv_columns()}
        merged = None
        for filename in sorted(os.listdir(path)):
            f = os.path.join(path, filename)
            if not os.path.isfile(f):
                raise ValueError(f"File {f} is not a file")
            df_ob = pd.read_csv(f, names=COLUMNS_NAMES["orderbook"])
            if self.sampling_type == SamplingType.TIME:
                df_ob = self._sampling_time(df_ob, self.sampling_time)
            merged = df_ob if merged is None else pd.concat([merged, df_ob], axis=0)

        # Ensure monotonic timestamps after concatenation. Daily CSVs are
        # already day-ordered by sorted(listdir), but within-day rows may
        # not have been if sampling re-ordered anything.
        #
        # Two correctness subtleties:
        #   1. Use _parse_unix_timestamp (auto-detects ms/us/ns/s for
        #      numeric Unix timestamps; also handles ISO date strings).
        #      Avoids silently mapping millisecond-int CSVs to 1970.
        #   2. Force datetime64[ns] BEFORE extracting int64. Pandas >=2.0
        #      preserves the input precision (e.g. datetime64[us] for
        #      ISO strings with 6 fractional digits) and .astype(int64)
        #      then returns microseconds-since-epoch, not nanoseconds.
        #      Casting to datetime64[ns] first makes ts_ns truly ns.
        merged["timestamp"] = self._parse_unix_timestamp(merged["timestamp"])
        merged = merged.dropna(subset=["timestamp"])
        merged = merged.sort_values("timestamp", kind="mergesort").reset_index(drop=True)
        merged["timestamp"] = merged["timestamp"].astype("datetime64[ns]")

        ts_ns = merged["timestamp"].astype("int64").to_numpy()

        # Sanity check: the timestamp span MUST match the requested
        # `dataset.dates` range to within a day. If the parser picked
        # the wrong unit (or the CSVs are corrupt) this catches it
        # before millions of misindexed rows get persisted.
        span_start = pd.Timestamp(ts_ns[0])
        span_end = pd.Timestamp(ts_ns[-1])
        expected_start = pd.Timestamp(self.date_trading_days[0])
        expected_end = pd.Timestamp(self.date_trading_days[1])
        if abs((span_start - expected_start).days) > 1 or abs((span_end - expected_end).days) > 1:
            raise RuntimeError(
                f"Timestamp parse looks wrong: ts.npy span is "
                f"{span_start} .. {span_end} but dataset.dates requested "
                f"{expected_start.date()} .. {expected_end.date()}. "
                f"Check the timestamp unit of the CSVs under {path}."
            )
        return merged, ts_ns


    def _prepare_dataframes(self, path):
        COLUMNS_NAMES = {"orderbook": ["timestamp",
                                       "sell1", "vsell1", "buy1", "vbuy1",
                                       "sell2", "vsell2", "buy2", "vbuy2",
                                       "sell3", "vsell3", "buy3", "vbuy3",
                                       "sell4", "vsell4", "buy4", "vbuy4",
                                       "sell5", "vsell5", "buy5", "vbuy5",
                                       "sell6", "vsell6", "buy6", "vbuy6",
                                       "sell7", "vsell7", "buy7", "vbuy7",
                                       "sell8", "vsell8", "buy8", "vbuy8",
                                       "sell9", "vsell9", "buy9", "vbuy9",
                                       "sell10", "vsell10", "buy10", "vbuy10"]}
        self.num_trading_days = len(os.listdir(path))
        split_days = self._split_days()
        self._create_dataframes_splitted(path, split_days, COLUMNS_NAMES)
        
        train_input = self.dataframes[0].values
        val_input = self.dataframes[1].values
        test_input = self.dataframes[2].values
        #create a dataframe for the labels
        for i, h in enumerate(cst.HORIZONS):
            train_labels = labeling(train_input, cst.LEN_SMOOTH, h)
            val_labels = labeling(val_input, cst.LEN_SMOOTH, h)
            test_labels = labeling(test_input, cst.LEN_SMOOTH, h)
            # labeling() returns shape[0] - h rows; pad with +inf so that
            # the labels DataFrame stays aligned with the orderbook rows.
            train_labels = np.concatenate([train_labels, np.full(shape=(train_input.shape[0] - train_labels.shape[0]), fill_value=np.inf)])
            val_labels = np.concatenate([val_labels, np.full(shape=(val_input.shape[0] - val_labels.shape[0]), fill_value=np.inf)])
            test_labels = np.concatenate([test_labels, np.full(shape=(test_input.shape[0] - test_labels.shape[0]), fill_value=np.inf)])
            col = "label_h{}".format(h)
            if i == 0:
                self.train_labels_horizons = pd.DataFrame(train_labels, columns=[col])
                self.val_labels_horizons = pd.DataFrame(val_labels, columns=[col])
                self.test_labels_horizons = pd.DataFrame(test_labels, columns=[col])
            else:
                self.train_labels_horizons[col] = train_labels
                self.val_labels_horizons[col] = val_labels
                self.test_labels_horizons[col] = test_labels
        
        # to conclude the preprocessing we normalize the dataframes
        self._normalize_dataframes()


    def _create_dataframes_splitted(self, path, split_days, COLUMNS_NAMES):
        # Initialize empty dataframes for each split
        train_orderbooks = None
        val_orderbooks = None
        test_orderbooks = None
        for i, filename in enumerate(sorted(os.listdir(path))):
            f = os.path.join(path, filename)
            if os.path.isfile(f):
                df_ob = pd.read_csv(f, names=COLUMNS_NAMES["orderbook"])
                # sample the dataframes according to the sampling type
                if self.sampling_type == SamplingType.TIME:
                    df_ob = self._sampling_time(df_ob, self.sampling_time)
                if i < split_days[0]:
                    train_orderbooks = df_ob if train_orderbooks is None else pd.concat([train_orderbooks, df_ob], axis=0)
                elif split_days[0] <= i < split_days[1]:
                    val_orderbooks = df_ob if val_orderbooks is None else pd.concat([val_orderbooks, df_ob], axis=0)
                else:
                    test_orderbooks = df_ob if test_orderbooks is None else pd.concat([test_orderbooks, df_ob], axis=0)
            else:
                raise ValueError(f"File {f} is not a file")
        # Save the splitted dataframes
        train_orderbooks = train_orderbooks.drop(columns=["timestamp"])
        val_orderbooks = val_orderbooks.drop(columns=["timestamp"])
        test_orderbooks = test_orderbooks.drop(columns=["timestamp"])
        self.dataframes = [train_orderbooks, val_orderbooks, test_orderbooks]


    def _normalize_dataframes(self):
        #apply z score to orderbooks
        for i in range(len(self.dataframes)):
            if (i == 0):
                self.dataframes[i], mean_size, mean_prices, std_size, std_prices = z_score_orderbook(self.dataframes[i])
            else:
                self.dataframes[i], _, _, _, _ = z_score_orderbook(self.dataframes[i], mean_size, mean_prices, std_size, std_prices)


    def _save(self, path_where_to_save):
        np.save(path_where_to_save + "/train.npy", self.train_set)
        np.save(path_where_to_save + "/val.npy", self.val_set)
        np.save(path_where_to_save + "/test.npy", self.test_set)


    def _split_days(self):
        train = int(self.num_trading_days * self.split_rates[0])
        val = int(self.num_trading_days * self.split_rates[1]) + train
        test = int(self.num_trading_days * self.split_rates[2]) + val
        print(f"There are {train} days for training, {val - train} days for validation and {test - val} days for testing")
        return [train, val, test]


    def _sampling_time(self, dataframe, time):
        # Convert the time column to datetime format if it's not already
        dataframe['timestamp'] = pd.to_datetime(dataframe['timestamp'], errors='coerce')
        # Resample the messages dataframe to get data at every second
        dataframe = dataframe.set_index('timestamp').resample(time).first().dropna().reset_index()
        return dataframe

    def _build_daily_csvs_from_kaggle(self, save_dir):
        print("Downloading BTC dataset from Kaggle...")
        path = kagglehub.dataset_download("siavashraz/bitcoin-perpetualbtcusdtp-limit-order-book-data")
        file = os.listdir(path)[0]
        file_path = os.path.join(path, file)
        print(f"Processing {file}...")

        df = pd.read_csv(filepath_or_buffer=file_path, index_col='Unnamed: 0', parse_dates=True)
        df.columns = np.arange(42)
        df = df.loc[:, [1, 22, 23, 2, 3, 24, 25, 4, 5, 26, 27, 6, 7, 28, 29, 8, 9, 30, 31, 10, 11, 32, 33, 12, 13, 34, 35, 14, 15, 36, 37, 16, 17, 38, 39, 18, 19, 40, 41, 20, 21]]
        df.columns = self._btc_csv_columns()
        df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')

        print("Splitting data by day and saving CSV files...")
        unique_dates = df["timestamp"].apply(lambda x: x.date()).unique()
        for date in unique_dates:
            date_str = date.strftime('%Y-%m-%d')
            day_data = df[df["timestamp"].apply(lambda x: x.date()) == date]
            filename = f"BTC_{date_str}_34200000_57600000_orderbook_10.csv"
            file_path = os.path.join(save_dir, filename)
            day_data.to_csv(file_path, index=False, header=False)
            print(f"Saved {filename} with {len(day_data)} records")

    def _build_daily_csvs_from_local_binance(self, save_dir):
        if not self.local_binance_dir:
            raise ValueError("dataset.local_binance_dir must be set when source=local_binance_parquet")

        symbol_dir = os.path.join(self.local_binance_dir, f"symbol={self.local_binance_symbol}")
        if not os.path.isdir(symbol_dir):
            raise ValueError(f"Binance symbol directory not found: {symbol_dir}")

        date_dirs = []
        for name in sorted(os.listdir(symbol_dir)):
            full_path = os.path.join(symbol_dir, name)
            if os.path.isdir(full_path) and name.startswith("date="):
                date_str = name.split("=", 1)[1]
                if self.date_trading_days[0] <= date_str <= self.date_trading_days[1]:
                    date_dirs.append((date_str, full_path))

        if not date_dirs:
            raise ValueError(
                f"No Binance date partitions found in range "
                f"[{self.date_trading_days[0]}, {self.date_trading_days[1]}] under {symbol_dir}"
            )

        print(f"Converting {len(date_dirs)} Binance parquet day(s) to BTC CSV format...")
        for date_str, date_dir in date_dirs:
            parquet_path = os.path.join(date_dir, "part.parquet")
            if not os.path.isfile(parquet_path):
                print(f"Skipping {date_str}: missing part.parquet")
                continue

            df = pd.read_parquet(parquet_path)
            day_data = self._binance_parquet_to_btc_format(df)

            filename = f"BTC_{date_str}_34200000_57600000_orderbook_10.csv"
            file_path = os.path.join(save_dir, filename)
            day_data.to_csv(file_path, index=False, header=False)
            print(f"Saved {filename} with {len(day_data)} records")

    def _btc_csv_columns(self):
        columns = ["timestamp"]
        for level in range(1, cst.N_LOB_LEVELS + 1):
            columns.extend([f"sell{level}", f"vsell{level}", f"buy{level}", f"vbuy{level}"])
        return columns

    def _binance_parquet_to_btc_format(self, dataframe):
        timestamp = self._parse_unix_timestamp(dataframe["timestamp"])
        out = pd.DataFrame({"timestamp": timestamp})

        for level in range(cst.N_LOB_LEVELS):
            out[f"sell{level+1}"] = dataframe[f"asks[{level}].price"]
            out[f"vsell{level+1}"] = dataframe[f"asks[{level}].amount"]
            out[f"buy{level+1}"] = dataframe[f"bids[{level}].price"]
            out[f"vbuy{level+1}"] = dataframe[f"bids[{level}].amount"]

        out = out.dropna(subset=["timestamp"]).reset_index(drop=True)
        return out[self._btc_csv_columns()]

    def _parse_unix_timestamp(self, series):
        valid = series.dropna()
        if valid.empty:
            return pd.to_datetime(series, errors="coerce")

        sample = valid.iloc[0]
        if isinstance(sample, str):
            return pd.to_datetime(series, errors="coerce")

        abs_median = np.abs(valid.astype("int64")).median()
        if abs_median > 1e17:
            unit = "ns"
        elif abs_median > 1e14:
            unit = "us"
        elif abs_median > 1e11:
            unit = "ms"
        else:
            unit = "s"
        return pd.to_datetime(series, unit=unit, errors="coerce")
