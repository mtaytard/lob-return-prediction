from torch.utils import data
import pytorch_lightning as pl
from torch.utils.data import DataLoader
import numpy as np
import torch
import constants as cst


class Dataset(data.Dataset):
    """Sliding-window dataset over a (features, labels) pair.

    Label alignment contract: `y[i]` must be the target at the *decision
    tick* (last row of `x[i:i+seq_size]`), not at tick `i`. Callers offset
    the label array upstream (see `label_window_offset()` in
    utils/utils_data.py) so `len(y) <= len(x)` and `y[i]` matches
    `pct_change[i + seq_size - len_smooth]`.

    Single-mode behaviour (unchanged): __getitem__ returns (x_window, y).

    Walk-forward additions (off by default; opt-in via constructor flags):
        - `global_offset`: integer offset added to the local index `i`
          before being returned. The intent is to recover the absolute
          row index of a window's last tick (in full_raw.npy) from its
          test-set position, so per-fold predictions can be keyed back
          to the global timeline. Single-mode passes 0 (or omits it).

        - `return_index`: when True, __getitem__ returns
          (x_window, y, global_idx). The global_idx points at the FIRST
          row of the input window, i.e. `global_offset + i`. The fold
          runner adds (seq_size - 1) downstream to obtain the "decision
          time" (last tick of the window). Single-mode leaves this False.

        - Invalid tail rows: classification uses label `-1`; regression
          uses NaN. The first invalid index caps dataset length so
          __getitem__ never surfaces a "no future" sample.
    """

    def __init__(self, x, y, seq_size, global_offset=0, return_index=False):
        self.seq_size = seq_size
        self.x = x
        self.y = y
        self.global_offset = int(global_offset)
        self.return_index = bool(return_index)

        if type(self.x) == np.ndarray:
            self.x = torch.from_numpy(x).float()
        if type(self.y) == np.ndarray:
            if np.issubdtype(y.dtype, np.floating):
                self.y = torch.from_numpy(y).float()
            else:
                self.y = torch.from_numpy(y).long()

        # Single-mode invariant (kept): a window of length seq_size must fit
        # inside x without slipping past the end.
        max_start = max(0, self.x.shape[0] - self.seq_size + 1)

        # Walk-forward: invalid tail rows are marked with NaN (regression)
        # or negative integers (classification). Find the first invalid row.
        #
        # Multi-horizon regression: y is 2-D (rows, num_horizons) and each
        # horizon column has its own invalid tail (the longest horizon
        # invalidates the most trailing rows). A row is unusable if ANY
        # horizon label is invalid, so reduce over the horizon axis — this
        # caps the dataset at the longest horizon's valid tail and keeps
        # every emitted sample fully labelled across all horizons.
        if self.y.numel() > 0:
            if self.y.is_floating_point():
                invalid = torch.isnan(self.y)
            else:
                invalid = self.y < 0
            if invalid.ndim > 1:
                invalid = invalid.any(dim=tuple(range(1, invalid.ndim)))
            if invalid.any():
                first_sentinel = int(torch.where(invalid)[0].min().item())
            else:
                first_sentinel = self.y.shape[0]
        else:
            first_sentinel = self.y.shape[0]

        self.length = min(first_sentinel, max_start, self.y.shape[0])
        self.data = self.x

    def __len__(self):
        return self.length

    def __getitem__(self, i):
        input = self.x[i:i + self.seq_size, :].contiguous()
        if self.return_index:
            return input, self.y[i], self.global_offset + i
        return input, self.y[i]
    

class DataModule(pl.LightningDataModule):
    def   __init__(self, train_set, val_set, batch_size, test_batch_size,  is_shuffle_train=True, test_set=None, num_workers=16):
        super().__init__()

        self.train_set = train_set
        self.val_set = val_set
        self.test_set = test_set
        self.batch_size = batch_size
        self.test_batch_size = test_batch_size
        self.is_shuffle_train = is_shuffle_train
        if train_set.data.device.type != cst.DEVICE:       #this is true only when we are using a GPU but the data is still on the CPU
            self.pin_memory = True
        else:
            self.pin_memory = False
        self.num_workers = num_workers

    def train_dataloader(self):
        return DataLoader(
            dataset=self.train_set,
            batch_size=self.batch_size,
            shuffle=self.is_shuffle_train,
            pin_memory=self.pin_memory,
            drop_last=False,
            num_workers=self.num_workers,
            persistent_workers=True
        )

    def val_dataloader(self):
        return DataLoader(
            dataset=self.val_set,
            batch_size=self.batch_size,
            shuffle=False,
            pin_memory=self.pin_memory,
            drop_last=False,
            num_workers=self.num_workers,
            persistent_workers=True
        )
    
    def test_dataloader(self):
        return DataLoader(
            dataset=self.test_set,
            batch_size=self.test_batch_size,
            shuffle=False,
            pin_memory=self.pin_memory,
            drop_last=False,
            num_workers=self.num_workers,
            persistent_workers=True
        )

        
    