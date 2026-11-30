"""Walk-forward (rolling) train/val/test loop for TLOB on BTC.

This is the Phase 2 sibling of `run.py`'s single-mode pipeline. It is
intentionally a separate top-level module so the single-mode code path
stays bit-for-bit unchanged.

Per-fold flow:
    1. Slice raw features, timestamps, and pct_change for the fold's
       [train_start, test_end) window.
    2. Fit z-score stats on the TRAIN portion of the slice only; apply
       to the whole slice (no leakage).
    3. Fit return-target mean/std on the TRAIN slice (bp); normalize
       train/val/test targets. Per-fold alpha_bp is stored for eval only.
    4. Build three sliding-window Datasets (train/val/test) from the
       normalized slice. The test Dataset returns 3-tuples so each
       prediction is keyed back to its absolute row in full_raw.npy.
    5. Construct an Engine — fresh weights (cold), inherited weights
       (warm), or re-use a frozen fold-0 model (frozen).
    6. Lightning Trainer.fit + Trainer.test.
    7. Write per-fold parquet of (true_return_bp, pred_return_bp, mid, ts,
       global_idx) plus a mean-return baseline parquet and meta JSON.

After the loop, the eval script (sub-phase 2c) globs the parquet files
and produces per-regime / per-fold metrics.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict
from typing import Optional

import lightning as L
import numpy as np
import omegaconf
import pandas as pd
import torch
from lightning.pytorch.callbacks import TQDMProgressBar
from lightning.pytorch.callbacks.early_stopping import EarlyStopping

import constants as cst
from config.config import Config
from models.engine import Engine
from preprocessing.dataset import Dataset, DataModule
from preprocessing.walkforward import (
    Fold,
    WalkForwardSplitter,
    ZScoreStats,
    apply_z_score,
    fit_z_score,
)
from utils.run_manifest import resolve_run_dir, write_run_manifest
from utils.utils_data import (
    alpha_bp_from_train_pct,
    build_pct_change_matrix,
    fit_return_target_stats,
    label_window_offset,
    pct_change_to_bp,
)

torch.serialization.add_safe_globals([omegaconf.listconfig.ListConfig])


# Looser than single-mode (patience=1, min_delta=0.002): walk-forward
# windows are tiny and val-loss is noisy across single epochs.
WF_EARLY_STOP_PATIENCE = 2
WF_EARLY_STOP_MIN_DELTA = 0.0005

# Pretraining (fold_mode="warm_pretrain") runs on a much larger leading
# window for many epochs, so we allow a more patient early-stop than the
# tiny per-fold windows do.
WF_PRETRAIN_EARLY_STOP_PATIENCE = 5


def _use_dual_attention(config: Config) -> bool:
    return bool(config.model.hyperparameters_fixed.get("use_dual_attention", False))


def _include_ofi(config: Config) -> bool:
    return bool(getattr(config.experiment, "include_ofi", False))


def _resolve_len_smooth(config: Config) -> int:
    """Future-smoothing window L. 1 = raw point return; default 5."""
    raw = getattr(config.experiment, "len_smooth", cst.LEN_SMOOTH)
    value = int(raw)
    if value < 1:
        raise ValueError(f"experiment.len_smooth={raw!r} must be an integer >= 1")
    return value


def _select_input_features(full_raw: np.ndarray, include_ofi: bool) -> np.ndarray:
    """Keep the classical 40 LOB columns, optionally plus trailing OFI.

    full_raw.npy is written with the book block first (N_BOOK_COLS), then
    optional per-level OFI. Labels/mids always read columns 0 and 2, so
    dropping the trailing block does not require re-preprocessing.
    """
    n_book = cst.N_BOOK_COLS
    if full_raw.ndim != 2 or full_raw.shape[1] < n_book:
        raise ValueError(
            f"full_raw.npy has shape {full_raw.shape}; expected at least "
            f"{n_book} leading LOB columns."
        )
    if include_ofi:
        print(
            f"  include_ofi=True: using all {full_raw.shape[1]} input columns"
        )
        return full_raw
    dropped = full_raw.shape[1] - n_book
    if dropped:
        print(
            f"  include_ofi=False: dropping {dropped} trailing OFI columns, "
            f"keeping {n_book} LOB features"
        )
    else:
        print(f"  include_ofi=False: {n_book} LOB features (no OFI block present)")
    return np.ascontiguousarray(full_raw[:, :n_book])


def _resolve_horizons(config: Config) -> list[int]:
    """Ordered, de-duplicated horizon list for multi-horizon walk-forward.

    Prefers `experiment.horizons` (the multi-horizon field); falls back to
    the single scalar `experiment.horizon` so legacy single-horizon configs
    still run (as a length-1 multi-horizon model).
    """
    raw = list(config.experiment.horizons) if config.experiment.horizons else []
    if not raw:
        raw = [int(config.experiment.horizon)]
    seen: set[int] = set()
    horizons: list[int] = []
    for h in raw:
        h = int(h)
        if h not in seen:
            horizons.append(h)
            seen.add(h)
    return horizons


def _init_wandb_run(
    *,
    config: Config,
    horizon: int,
    seed: int,
    fold_mode: str,
    fold_start: int,
    fold_end: int,
    n_folds_total: int,
    forecast_dir: str,
    use_dual_attention: bool,
    include_ofi: bool,
) -> None:
    """Start one W&B run per walk-forward process/horizon, if enabled."""
    if not config.experiment.is_wandb:
        return

    import wandb

    if wandb.run is not None:
        return

    try:
        config_payload = omegaconf.OmegaConf.to_container(config, resolve=True)
    except Exception:
        config_payload = {}

    slurm_job_id = os.environ.get("SLURM_JOB_ID", "")
    slurm_array_task_id = os.environ.get("SLURM_ARRAY_TASK_ID", "")
    attention = "dual" if use_dual_attention else "temporal"
    features = "ofi" if include_ofi else "lob40"
    run_name = (
        f"wf_h{horizon}_{fold_mode}_{attention}_{features}_seed{seed}"
        f"_folds{fold_start}-{fold_end}"
    )
    if slurm_job_id:
        run_name = f"{run_name}_job{slurm_job_id}_{slurm_array_task_id}"

    wandb.init(
        project=cst.PROJECT_NAME,
        entity=os.environ.get("WANDB_ENTITY") or None,
        name=run_name,
        config={
            "config": config_payload,
            "horizon": horizon,
            "seed": seed,
            "fold_mode": fold_mode,
            "fold_start": fold_start,
            "fold_end": fold_end,
            "n_folds_total": n_folds_total,
            "forecast_dir": forecast_dir,
            "use_dual_attention": use_dual_attention,
            "include_ofi": include_ofi,
            "len_smooth": _resolve_len_smooth(config),
            "slurm_job_id": slurm_job_id,
            "slurm_array_task_id": slurm_array_task_id,
        },
        tags=[
            "walkforward",
            fold_mode,
            f"h{horizon}",
            f"attn_{attention}",
            f"feat_{features}",
            f"smooth{_resolve_len_smooth(config)}",
        ],
    )
    wandb.define_metric("fold/idx")
    wandb.define_metric("fold/*", step_metric="fold/idx")
    wandb.define_metric("test/*", step_metric="fold/idx")


def _wandb_log(metrics: dict, *, step: Optional[int] = None) -> None:
    """Best-effort W&B logging used by walk-forward and pretrain paths."""
    try:
        import wandb

        if wandb.run is None:
            return
        cleaned = {}
        for key, value in metrics.items():
            if value is None:
                continue
            if isinstance(value, torch.Tensor):
                value = value.detach().float().cpu()
                value = value.item() if value.numel() == 1 else value.numpy()
            elif isinstance(value, np.generic):
                value = value.item()
            cleaned[key] = value
        if cleaned:
            wandb.log(cleaned, step=step)
    except Exception as exc:
        print(f"  WARNING: wandb logging failed: {exc!r}")


def _finish_wandb_run() -> None:
    try:
        import wandb

        if wandb.run is not None:
            wandb.finish()
    except Exception as exc:
        print(f"  WARNING: wandb finish failed: {exc!r}")


def _trainer_root_dir(fold_dir_ckpt: str) -> str:
    """Stable Lightning root on scratch — avoids os.getcwd() on deleted CWD."""
    root = os.path.join(cst.DIR_SAVED_MODEL, "TLOB", fold_dir_ckpt)
    os.makedirs(root, exist_ok=True)
    return root


def run_walkforward(config: Config, accelerator: str) -> None:
    """Top-level walk-forward entry point. Called from main.py when
    `experiment.mode=walkforward`."""
    seq_size = config.model.hyperparameters_fixed["seq_size"]
    horizons = _resolve_horizons(config)
    dataset_name = config.dataset.type.value
    seed = config.experiment.seed
    fold_mode = config.experiment.fold_mode
    use_dual_attention = _use_dual_attention(config)
    include_ofi = _include_ofi(config)
    len_smooth = _resolve_len_smooth(config)

    if fold_mode not in {"cold", "warm", "frozen", "warm_pretrain"}:
        raise ValueError(
            f"experiment.fold_mode={fold_mode!r} must be 'cold', 'warm', "
            f"'frozen', or 'warm_pretrain'"
        )

    for h in horizons:
        if h not in cst.HORIZONS:
            raise ValueError(
                f"horizon {h} (from experiment.horizons={horizons}) not in "
                f"cst.HORIZONS={cst.HORIZONS}"
            )
    h_idx = [cst.HORIZONS.index(h) for h in horizons]
    max_horizon = max(horizons)
    horizons_tag = cst.format_horizons(horizons)

    # ---- Load preprocessed walk-forward artifacts -----------------------
    btc_dir = os.path.join(cst.DATA_DIR, "BTC")
    full_raw = np.load(os.path.join(btc_dir, "full_raw.npy"))
    book_raw = np.ascontiguousarray(full_raw[:, : cst.N_BOOK_COLS])
    # Recompute targets from the book so experiment.len_smooth can change
    # without re-preprocessing. pct_change.npy (always written with
    # cst.LEN_SMOOTH) is left on disk for the oracle helper but is not
    # the training-time source of truth.
    pct_change = build_pct_change_matrix(book_raw, len_smooth, cst.HORIZONS)
    full_raw = _select_input_features(full_raw, include_ofi)
    ts = np.load(os.path.join(btc_dir, "ts.npy"))                        # (N,) int64 ns

    print(
        f"Loaded walk-forward artifacts:\n"
        f"  full_raw.npy   shape={full_raw.shape}  "
        f"(features={full_raw.shape[1]}, include_ofi={include_ofi})\n"
        f"  targets        recomputed  len_smooth={len_smooth}  "
        f"shape={pct_change.shape}\n"
        f"  ts.npy         shape={ts.shape}  "
        f"({pd.to_datetime(ts[0])} .. {pd.to_datetime(ts[-1])})"
    )

    # ---- Build the splitter --------------------------------------------
    # `min_train_rows` must accommodate at least one full input window plus
    # the label-window offset (see label_window_offset()) and horizon tail.
    splitter = WalkForwardSplitter(
        ts=ts,
        train_seconds=config.experiment.train_minutes * 60.0,
        val_seconds=config.experiment.val_minutes * 60.0,
        test_seconds=config.experiment.test_minutes * 60.0,
        step_seconds=config.experiment.step_minutes * 60.0,
        min_train_rows=seq_size + max_horizon + 1,
        min_test_rows=seq_size + max_horizon + 1,
    )
    print(f"Splitter summary: {json.dumps(splitter.summary(), default=str, indent=2)}")

    # ---- Resolve fold range --------------------------------------------
    fold_start = max(0, int(config.experiment.fold_start))
    fold_end_raw = int(config.experiment.fold_end)
    n_folds_total = len(splitter)
    fold_end = n_folds_total if fold_end_raw < 0 else min(fold_end_raw, n_folds_total)
    if fold_start >= fold_end:
        raise ValueError(
            f"Empty fold range: fold_start={fold_start} fold_end={fold_end} "
            f"(total folds available: {n_folds_total})"
        )
    print(f"Running folds [{fold_start}, {fold_end}) of {n_folds_total} total")

    # ---- Directories ---------------------------------------------------
    if not str(getattr(config.experiment, "name", "") or "").strip():
        print(
            "  WARNING: experiment.name is unset, falling back to the legacy "
            "derived run directory. Two tests that differ only in a knob "
            "absent from that name (fold_mode, pretrain_minutes, loss, "
            "schedule) will overwrite each other. Pass experiment.name=B0."
        )
    base_run_dir = resolve_run_dir(
        config,
        dataset_name=dataset_name,
        seq_size=seq_size,
        horizons=horizons,
        seed=seed,
    )
    # Lightning roots are built relative to $TLOB_CKPT_DIR/TLOB.
    base_dir_ckpt = os.path.relpath(
        base_run_dir, os.path.join(cst.DIR_SAVED_MODEL, "TLOB")
    )
    forecast_dir = (
        config.experiment.forecast_dir
        or os.path.join(base_run_dir, "forecasts")
    )
    os.makedirs(forecast_dir, exist_ok=True)

    # Records what this test is, and refuses to continue if base_run_dir
    # already belongs to a test with different settings.
    write_run_manifest(
        base_run_dir,
        config,
        horizons,
        allow_overwrite=bool(getattr(config.experiment, "allow_run_overwrite", False)),
        extra={"forecast_dir": forecast_dir},
    )

    print(f"Run dir:   {base_run_dir}")
    print(f"Attention: {'dual' if use_dual_attention else 'temporal-only'}")
    print(f"len_smooth={len_smooth}  ({'raw point return' if len_smooth == 1 else 'future-smoothed target'})")
    print(f"Features:  {full_raw.shape[1]} ({'LOB+OFI' if include_ofi else 'LOB-only'})")
    print(
        f"hidden_dim={config.model.hyperparameters_fixed['hidden_dim']}  "
        f"num_layers={config.model.hyperparameters_fixed['num_layers']}  "
        f"num_heads={config.model.hyperparameters_fixed['num_heads']}"
    )
    print(f"Seed:      {seed}")
    print(f"Forecast dir: {forecast_dir}")
    _init_wandb_run(
        config=config,
        horizon=horizons_tag,
        seed=seed,
        fold_mode=fold_mode,
        fold_start=fold_start,
        fold_end=fold_end,
        n_folds_total=n_folds_total,
        forecast_dir=forecast_dir,
        use_dual_attention=use_dual_attention,
        include_ofi=include_ofi,
    )

    # ---- Optional long pretraining (fold_mode="warm_pretrain") ----------
    prev_state_dict: Optional[dict] = None
    frozen_model: Optional[Engine] = None
    # Folds whose TEST window starts before this timestamp overlap the
    # pretrain window and are skipped to keep OOS predictions leakage-free.
    pretrain_cutoff_ts: Optional[int] = None

    if fold_mode == "warm_pretrain":
        t0 = int(ts[0])
        pretrain_minutes = float(config.experiment.pretrain_minutes)
        pretrain_val_minutes = float(config.experiment.pretrain_val_minutes)
        if pretrain_val_minutes >= pretrain_minutes:
            raise ValueError(
                f"pretrain_val_minutes={pretrain_val_minutes} must be < "
                f"pretrain_minutes={pretrain_minutes}"
            )
        pretrain_end_ts = t0 + int(pretrain_minutes * 60.0 * 1e9)
        pretrain_val_start_ts = pretrain_end_ts - int(pretrain_val_minutes * 60.0 * 1e9)
        if pretrain_end_ts >= int(ts[-1]):
            raise ValueError(
                f"pretrain_minutes={pretrain_minutes} covers the whole dataset; "
                f"no rows left for the walk-forward."
            )
        pretrain_end_row = int(np.searchsorted(ts, pretrain_end_ts, side="left"))
        pretrain_val_start_row = int(np.searchsorted(ts, pretrain_val_start_ts, side="left"))
        pretrain_cutoff_ts = pretrain_end_ts

        pretrain_state_path = os.path.join(base_run_dir, "pretrain_state.pt")
        if fold_start > 0 and os.path.exists(pretrain_state_path):
            # SLURM resume: reuse the cached base weights instead of redoing
            # the (expensive) long pretraining.
            print(f"Resuming: loading cached pretrain weights {pretrain_state_path}")
            prev_state_dict = torch.load(pretrain_state_path, map_location="cpu")
            _wandb_log({
                "pretrain/cache_hit": 1,
                "pretrain/state_path": pretrain_state_path,
            })
        else:
            print(
                f"\n{'=' * 70}\n"
                f"Pretraining on leading window [0, {pretrain_end_row}) "
                f"({pretrain_minutes:.0f} min, {pretrain_val_minutes:.0f} min val tail)\n"
                f"  max_epochs={config.experiment.pretrain_max_epochs}\n"
                f"{'=' * 70}"
            )
            prev_state_dict = _run_pretrain(
                config=config,
                accelerator=accelerator,
                h_idx=h_idx,
                horizons=horizons,
                seq_size=seq_size,
                full_raw=full_raw,
                pct_change=pct_change,
                ts=ts,
                base_dir_ckpt=base_dir_ckpt,
                pretrain_train_end_row=pretrain_val_start_row,
                pretrain_end_row=pretrain_end_row,
            )
            torch.save(prev_state_dict, pretrain_state_path)
            print(f"Saved pretrain weights to {pretrain_state_path}")

    # ---- Fold loop -----------------------------------------------------
    walk_t0 = time.perf_counter()

    for fold in splitter:
        if fold.idx < fold_start:
            continue
        if fold.idx >= fold_end:
            break
        # Skip folds whose test window overlaps the pretrain window.
        if pretrain_cutoff_ts is not None and fold.val_end_ts < pretrain_cutoff_ts:
            continue

        fold_t0 = time.perf_counter()
        print(f"\n{'=' * 70}\nFold {fold.idx:04d}\n{'=' * 70}")
        print(
            f"  rows: train={fold.n_train}  val={fold.n_val}  test={fold.n_test}\n"
            f"  ts:   {pd.to_datetime(fold.train_start_ts)} .. "
            f"{pd.to_datetime(fold.test_end_ts)}"
        )

        prev_state_dict, frozen_model = _run_one_fold(
            config=config,
            accelerator=accelerator,
            fold=fold,
            h_idx=h_idx,
            horizons=horizons,
            seq_size=seq_size,
            full_raw=full_raw,
            pct_change=pct_change,
            ts=ts,
            base_dir_ckpt=base_dir_ckpt,
            forecast_dir=forecast_dir,
            fold_mode=fold_mode,
            prev_state_dict=prev_state_dict,
            frozen_model=frozen_model,
        )

        print(f"  fold {fold.idx:04d} wall time: {time.perf_counter() - fold_t0:.1f}s")

    total_secs = time.perf_counter() - walk_t0
    print(
        f"\n{'=' * 70}\n"
        f"Walk-forward complete: {fold_end - fold_start} folds in {total_secs:.1f}s\n"
        f"Forecasts written to: {forecast_dir}\n"
        f"{'=' * 70}"
    )
    _wandb_log({
        "walkforward/total_secs": total_secs,
        "walkforward/fold_start": fold_start,
        "walkforward/fold_end": fold_end,
    })
    _finish_wandb_run()


def _run_one_fold(
    *,
    config: Config,
    accelerator: str,
    fold: Fold,
    h_idx: list[int],
    horizons: list[int],
    seq_size: int,
    full_raw: np.ndarray,
    pct_change: np.ndarray,
    ts: np.ndarray,
    base_dir_ckpt: str,
    forecast_dir: str,
    fold_mode: str,
    prev_state_dict: Optional[dict],
    frozen_model: Optional[Engine],
) -> tuple[Optional[dict], Optional[Engine]]:
    """Train (or just test, for frozen), persist per-fold artifacts, and
    return the updated (prev_state_dict, frozen_model) carry-over slots."""
    feat_slice = full_raw[fold.train_start:fold.test_end]
    # (rows, H): one pct_change column per requested horizon.
    pct_slice = pct_change[fold.train_start:fold.test_end][:, h_idx]

    # --- Fold-local z-score (fit on train only) ----------------------
    # Leading 4*N_LOB_LEVELS columns are the book (shared price/size
    # stats); any trailing columns (e.g. per-level OFI) are z-scored
    # per column. Legacy 40-column artifacts have no trailing block.
    stats = fit_z_score(
        feat_slice[:fold.n_train], n_book_cols=cst.N_BOOK_COLS
    )
    feat_norm = apply_z_score(feat_slice, stats)

    # --- Fold-local labelling alpha (fit on train only, per horizon) -
    train_pct = pct_slice[:fold.n_train]
    alpha_pct, alpha_bp = _fit_per_horizon_alpha(train_pct, horizons, fold.idx)

    returns_slice_bp = pct_change_to_bp(pct_slice)
    returns_slice_bp[~np.isfinite(pct_slice)] = np.nan

    # --- Per-window slicing ------------------------------------------
    # Align labels with the decision tick (last row of each input window),
    # matching btc_load() / run.py single-mode semantics. Each horizon has
    # its own label_window_offset (seq_size - min(len_smooth, h)).
    label_offsets = _per_horizon_label_offsets(seq_size, horizons, _resolve_len_smooth(config))
    n_train = fold.n_train
    n_val = fold.n_val
    n_test = fold.n_test

    train_feat = feat_norm[:n_train]
    val_feat = feat_norm[n_train:n_train + n_val]
    test_feat = feat_norm[n_train + n_val:]
    train_returns_bp = _build_aligned_labels(
        returns_slice_bp, 0, n_train, seq_size, label_offsets
    )
    val_returns_bp = _build_aligned_labels(
        returns_slice_bp, n_train, n_val, seq_size, label_offsets
    )
    test_returns_bp = _build_aligned_labels(
        returns_slice_bp, n_train + n_val, n_test, seq_size, label_offsets
    )

    # Per-horizon target normalization (mean/std vectors of length H).
    mean_bp, std_bp, target_stats = _fit_per_horizon_target_stats(
        train_returns_bp, horizons
    )

    train_labels = (train_returns_bp - mean_bp) / std_bp
    val_labels = (val_returns_bp - mean_bp) / std_bp
    test_labels = (test_returns_bp - mean_bp) / std_bp

    for j, h in enumerate(horizons):
        _print_return_dist(f"train h{h}", train_returns_bp[:, j])
        _print_return_dist(f"val h{h}", val_returns_bp[:, j])
        _print_return_dist(f"test h{h}", test_returns_bp[:, j])
        print(
            f"  h{h} target norm (train): mean_bp={mean_bp[j]:.6f} "
            f"std_bp={std_bp[j]:.6f}  alpha: pct={alpha_pct[j]:.6e} "
            f"bp={alpha_bp[j]:.4f}"
        )

    # --- Datasets / DataModule ---------------------------------------
    train_set = Dataset(train_feat, train_labels, seq_size)
    val_set = Dataset(val_feat, val_labels, seq_size)
    # global_offset points at the absolute row index of test_feat[0] in
    # full_raw.npy, so __getitem__(i) returns global_idx = global_offset + i
    # (first row of the input window). The decision time is global_idx +
    # (seq_size - 1); test_labels[i, j] is horizon j's label at that tick
    # thanks to the per-horizon offsets applied above.
    test_set = Dataset(
        test_feat,
        test_labels,
        seq_size,
        global_offset=fold.train_start + fold.n_train + fold.n_val,
        return_index=True,
    )

    if len(test_set) == 0:
        print(f"  fold {fold.idx}: test set has 0 valid samples — skipping.")
        return prev_state_dict, frozen_model

    data_module = DataModule(
        train_set=train_set,
        val_set=val_set,
        test_set=test_set,
        batch_size=config.dataset.batch_size,
        test_batch_size=config.dataset.batch_size * 4,
        # Slightly higher than single mode (4) — SLURM gives us 8 CPUs.
        num_workers=6,
    )

    # --- Engine: fresh / warm / frozen --------------------------------
    fold_dir_ckpt = f"{base_dir_ckpt}/fold_{fold.idx:04d}"

    if fold_mode == "frozen" and frozen_model is not None:
        print("  fold_mode=frozen: re-using fold-0 model, skipping fit")
        model = frozen_model
        # Re-target the run_dir so per-fold test_metrics_h{H}.json is
        # written under the correct fold subfolder.
        model.dir_ckpt = fold_dir_ckpt
        # Test parquet uses this fold's target normalization; denorm must match.
        model.target_mean_bp = mean_bp
        model.target_std_bp = std_bp
        skip_fit = True
    else:
        model = _build_engine(
            config=config,
            seq_size=seq_size,
            horizons=horizons,
            fold_dir_ckpt=fold_dir_ckpt,
            num_features=full_raw.shape[1],
            target_mean_bp=mean_bp,
            target_std_bp=std_bp,
        )
        if fold_mode in ("warm", "warm_pretrain") and prev_state_dict is not None:
            print(f"  fold_mode={fold_mode}: loading state_dict from previous step")
            # strict=False allows minor key drift if Lightning ever
            # adds buffers in future versions; the model architecture
            # itself is identical so the actual keys all match today.
            model.load_state_dict(prev_state_dict, strict=False)
        skip_fit = False

    trainer = L.Trainer(
        accelerator=accelerator,
        precision=cst.PRECISION,
        max_epochs=config.experiment.walkforward_max_epochs,
        default_root_dir=_trainer_root_dir(fold_dir_ckpt),
        callbacks=[
            EarlyStopping(
                monitor="val_loss",
                mode="min",
                patience=WF_EARLY_STOP_PATIENCE,
                verbose=False,
                min_delta=WF_EARLY_STOP_MIN_DELTA,
            ),
            TQDMProgressBar(refresh_rate=1000),
        ],
        num_sanity_val_steps=0,
        detect_anomaly=False,
        check_val_every_n_epoch=1,
        enable_model_summary=False,
        # Walk-forward uses last-epoch weights (see comment below fit).
        # Lightning's default ModelCheckpoint writes to ./checkpoints/
        # (home on clusters when hydra.job.chdir=False) and is unused here.
        enable_checkpointing=False,
        logger=False,
    )

    fit_t0 = time.perf_counter()
    epochs_run = 0
    if not skip_fit:
        trainer.fit(
            model,
            data_module.train_dataloader(),
            data_module.val_dataloader(),
        )
        # Lightning's `current_epoch` is post-incremented after each
        # epoch finishes (so it equals the count of completed epochs).
        epochs_run = trainer.current_epoch

        # Unlike single-mode, we deliberately do NOT reload the
        # "best" checkpoint here. Three reasons:
        #   1. With a 1-3 epoch budget on a 30-min window, "best" and
        #      "last" differ negligibly; EMA already smooths the weights.
        #   2. Skipping the reload halves per-fold I/O on the cluster.
        #   3. Avoids cross-environment torch.load weights_only pickle
        #      issues when checkpoints are reloaded between PyTorch
        #      versions (cluster <2.6 vs local >=2.6).
        # The .pt file Engine wrote during val improvement is still
        # available on disk for offline inspection; we just don't
        # re-load it into the test path.

    fit_secs = time.perf_counter() - fit_t0

    # --- Forecast pass ------------------------------------------------
    test_t0 = time.perf_counter()
    test_output = trainer.test(model, data_module.test_dataloader(), verbose=False)
    test_secs = time.perf_counter() - test_t0

    # --- Write per-fold parquet --------------------------------------
    parquet_path = os.path.join(forecast_dir, f"fold_{fold.idx:04d}.parquet")
    _write_fold_parquet(
        model=model,
        fold=fold,
        seq_size=seq_size,
        ts=ts,
        full_raw=full_raw,
        horizons=horizons,
        out_path=parquet_path,
    )

    # --- Write baseline parquet --------------------------------------
    baseline_path = os.path.join(forecast_dir, f"fold_{fold.idx:04d}_baseline.parquet")
    _write_baseline_parquet(
        train_returns_bp=train_returns_bp,
        model=model,
        fold=fold,
        seq_size=seq_size,
        ts=ts,
        full_raw=full_raw,
        horizons=horizons,
        out_path=baseline_path,
        baseline_type=config.experiment.baseline_type,
    )

    # --- Write fold meta ---------------------------------------------
    meta_path = os.path.join(forecast_dir, f"fold_{fold.idx:04d}_meta.json")
    _write_fold_meta(
        fold=fold,
        horizons=horizons,
        alpha_pct=alpha_pct,
        alpha_bp=alpha_bp,
        target_stats=target_stats,
        z_stats=stats,
        label_offsets={f"h{h}": int(o) for h, o in zip(horizons, label_offsets)},
        train_returns_bp=train_returns_bp,
        val_returns_bp=val_returns_bp,
        test_returns_bp=test_returns_bp,
        epochs_run=epochs_run,
        best_val_loss=float(model.min_loss) if np.isfinite(model.min_loss) else None,
        fit_secs=fit_secs,
        test_secs=test_secs,
        last_ckpt_path=getattr(model, "last_path_ckpt", None),
        seed=config.experiment.seed,
        fold_mode=fold_mode,
        test_output=test_output,
        out_path=meta_path,
    )
    test_metrics = test_output[0] if test_output else {}
    fold_log = {
        "fold/idx": fold.idx,
        "fold/epochs_run": epochs_run,
        "fold/best_val_loss": float(model.min_loss) if np.isfinite(model.min_loss) else None,
        "fold/fit_secs": fit_secs,
        "fold/test_secs": test_secs,
        "fold/n_train": fold.n_train,
        "fold/n_val": fold.n_val,
        "fold/n_test": fold.n_test,
        "test/loss": test_metrics.get("test_loss"),
        "test/mse_bp": test_metrics.get("test_mse_bp"),
        "test/pearson": test_metrics.get("test_pearson"),
        "test/directional_accuracy": test_metrics.get("test_directional_accuracy"),
    }
    for j, h in enumerate(horizons):
        fold_log[f"fold/target_mean_bp_h{h}"] = float(mean_bp[j])
        fold_log[f"fold/target_std_bp_h{h}"] = float(std_bp[j])
        fold_log[f"fold/alpha_bp_h{h}"] = float(alpha_bp[j])
        fold_log[f"test/pearson_h{h}"] = test_metrics.get(f"test_pearson_h{h}")
        fold_log[f"test/directional_accuracy_h{h}"] = test_metrics.get(
            f"test_directional_accuracy_h{h}"
        )
    _wandb_log(fold_log)

    # --- Cross-fold carry-over ---------------------------------------
    if fold_mode in ("warm", "warm_pretrain"):
        new_prev = {k: v.detach().clone() for k, v in model.state_dict().items()}
        return new_prev, frozen_model
    if fold_mode == "frozen" and frozen_model is None:
        return prev_state_dict, model
    return prev_state_dict, frozen_model


def _build_engine(
    *,
    config: Config,
    seq_size: int,
    horizons: list[int],
    fold_dir_ckpt: str,
    num_features: int,
    target_mean_bp: np.ndarray,
    target_std_bp: np.ndarray,
) -> Engine:
    """Construct a fresh multi-horizon TLOB Engine for one fold.

    The shared-trunk model emits one return prediction per horizon
    (num_outputs = len(horizons)); target_mean_bp/target_std_bp are
    per-horizon vectors used to denormalize each output column.
    """
    return Engine(
        seq_size=seq_size,
        horizon=horizons[0],
        horizons=horizons,
        max_epochs=config.experiment.walkforward_max_epochs,
        model_type=config.model.type.value,
        is_wandb=config.experiment.is_wandb,
        experiment_type=config.experiment.type,
        lr=config.model.hyperparameters_fixed["lr"],
        optimizer=config.experiment.optimizer,
        weight_decay=config.experiment.weight_decay,
        dir_ckpt=fold_dir_ckpt,
        hidden_dim=config.model.hyperparameters_fixed["hidden_dim"],
        num_layers=config.model.hyperparameters_fixed["num_layers"],
        num_features=num_features,
        dataset_type=config.dataset.type.value,
        num_heads=config.model.hyperparameters_fixed["num_heads"],
        is_sin_emb=config.model.hyperparameters_fixed["is_sin_emb"],
        use_dual_attention=_use_dual_attention(config),
        len_test_dataloader=1,
        task="regression",
        target_mean_bp=target_mean_bp,
        target_std_bp=target_std_bp,
        regression_loss=config.experiment.regression_loss,
        huber_delta=config.experiment.huber_delta,
        huber_weight_alpha=config.experiment.huber_weight_alpha,
        corr_loss_lambda=config.experiment.corr_loss_lambda,
        lr_scheduler=config.experiment.lr_scheduler,
        lr_warmup_pct=config.experiment.lr_warmup_pct,
        lr_min_frac=config.experiment.lr_min_frac,
    )


def _run_pretrain(
    *,
    config: Config,
    accelerator: str,
    h_idx: list[int],
    horizons: list[int],
    seq_size: int,
    full_raw: np.ndarray,
    pct_change: np.ndarray,
    ts: np.ndarray,
    base_dir_ckpt: str,
    pretrain_train_end_row: int,
    pretrain_end_row: int,
) -> dict:
    """Long initial training on the leading [0, pretrain_end_row) window.

    Mirrors the per-fold preprocessing (fold-local z-score + per-horizon
    return-target normalization fit on the train slice only) but on a much
    larger window and with `experiment.pretrain_max_epochs`. The last
    `pretrain_val_minutes` of the window are held out as validation for
    early stopping. Returns a state_dict to seed the first warm fold.
    """
    train_end = pretrain_train_end_row
    val_end = pretrain_end_row

    feat_slice = full_raw[:val_end]
    pct_slice = pct_change[:val_end][:, h_idx]   # (rows, H)

    stats = fit_z_score(feat_slice[:train_end], n_book_cols=cst.N_BOOK_COLS)
    feat_norm = apply_z_score(feat_slice, stats)

    returns_slice_bp = pct_change_to_bp(pct_slice)
    returns_slice_bp[~np.isfinite(pct_slice)] = np.nan

    label_offsets = _per_horizon_label_offsets(seq_size, horizons, _resolve_len_smooth(config))

    train_feat = feat_norm[:train_end]
    val_feat = feat_norm[train_end:val_end]
    train_returns_bp = _build_aligned_labels(
        returns_slice_bp, 0, train_end, seq_size, label_offsets
    )
    val_returns_bp = _build_aligned_labels(
        returns_slice_bp, train_end, val_end - train_end, seq_size, label_offsets
    )

    finite_train = train_returns_bp[np.isfinite(train_returns_bp)]
    if finite_train.size == 0:
        raise RuntimeError(
            "Pretrain window has no finite pct_change rows in its train slice; "
            "increase pretrain_minutes."
        )

    mean_bp, std_bp, _ = _fit_per_horizon_target_stats(train_returns_bp, horizons)

    train_labels = (train_returns_bp - mean_bp) / std_bp
    val_labels = (val_returns_bp - mean_bp) / std_bp

    for j, h in enumerate(horizons):
        _print_return_dist(f"pretrain-train h{h}", train_returns_bp[:, j])
        _print_return_dist(f"pretrain-val h{h}", val_returns_bp[:, j])
        print(
            f"  pretrain h{h} target norm (train): mean_bp={mean_bp[j]:.6f} "
            f"std_bp={std_bp[j]:.6f}"
        )

    train_set = Dataset(train_feat, train_labels, seq_size)
    val_set = Dataset(val_feat, val_labels, seq_size)
    data_module = DataModule(
        train_set=train_set,
        val_set=val_set,
        test_set=val_set,  # unused; the pretrain phase never calls trainer.test
        batch_size=config.dataset.batch_size,
        test_batch_size=config.dataset.batch_size * 4,
        num_workers=6,
    )

    model = _build_engine(
        config=config,
        seq_size=seq_size,
        horizons=horizons,
        fold_dir_ckpt=f"{base_dir_ckpt}/pretrain",
        num_features=full_raw.shape[1],
        target_mean_bp=mean_bp,
        target_std_bp=std_bp,
    )
    # _build_engine wires max_epochs from walkforward_max_epochs; override
    # so the (cosmetic) saved hparam reflects the real pretrain budget.
    model.max_epochs = config.experiment.pretrain_max_epochs

    pretrain_dir_ckpt = f"{base_dir_ckpt}/pretrain"
    trainer = L.Trainer(
        accelerator=accelerator,
        precision=cst.PRECISION,
        max_epochs=config.experiment.pretrain_max_epochs,
        default_root_dir=_trainer_root_dir(pretrain_dir_ckpt),
        callbacks=[
            EarlyStopping(
                monitor="val_loss",
                mode="min",
                # Configurable (experiment.pretrain_early_stop_patience);
                # default matches the legacy WF_PRETRAIN_EARLY_STOP_PATIENCE.
                patience=int(
                    getattr(
                        config.experiment,
                        "pretrain_early_stop_patience",
                        WF_PRETRAIN_EARLY_STOP_PATIENCE,
                    )
                ),
                verbose=False,
                min_delta=WF_EARLY_STOP_MIN_DELTA,
            ),
            TQDMProgressBar(refresh_rate=1000),
        ],
        num_sanity_val_steps=0,
        detect_anomaly=False,
        check_val_every_n_epoch=1,
        enable_model_summary=False,
        enable_checkpointing=False,
        logger=False,
    )

    pre_t0 = time.perf_counter()
    trainer.fit(
        model,
        data_module.train_dataloader(),
        data_module.val_dataloader(),
    )
    pretrain_secs = time.perf_counter() - pre_t0
    print(
        f"  pretraining done: {trainer.current_epoch} epochs in "
        f"{pretrain_secs:.1f}s "
        f"(best_val_loss={float(model.min_loss):.6f})"
    )
    # --- Seed the folds with the BEST-val weights, not the last epoch ----
    # Engine.model_checkpointing saves a Lightning checkpoint every time
    # val_loss improves (with EMA-averaged parameters — the exact weights
    # validation scored) and records it in last_path_ckpt. With early
    # stopping, the last epoch is by construction `patience` epochs past
    # the best one, so reloading the best snapshot is strictly better.
    # Fall back to the in-memory last-epoch weights if the reload fails
    # (e.g. no checkpoint written because val never improved).
    best_ckpt_loaded = False
    best_ckpt_path = getattr(model, "last_path_ckpt", None)
    if best_ckpt_path and os.path.exists(best_ckpt_path):
        try:
            ckpt = torch.load(best_ckpt_path, map_location="cpu")
            state_dict = ckpt["state_dict"]
            model.load_state_dict(state_dict, strict=False)
            best_ckpt_loaded = True
            print(f"  loaded best-val pretrain checkpoint: {best_ckpt_path}")
        except Exception as exc:
            print(
                f"  WARNING: failed to reload best pretrain checkpoint "
                f"({exc!r}); falling back to last-epoch weights"
            )
    else:
        print(
            "  WARNING: no best-val checkpoint found; "
            "using last-epoch weights for warm start"
        )

    pretrain_log = {
        "pretrain/cache_hit": 0,
        "pretrain/epochs_run": trainer.current_epoch,
        "pretrain/best_val_loss": float(model.min_loss),
        "pretrain/fit_secs": pretrain_secs,
        "pretrain/train_rows": train_end,
        "pretrain/val_rows": val_end - train_end,
        "pretrain/best_ckpt_loaded": int(best_ckpt_loaded),
    }
    for j, h in enumerate(horizons):
        pretrain_log[f"pretrain/target_mean_bp_h{h}"] = float(mean_bp[j])
        pretrain_log[f"pretrain/target_std_bp_h{h}"] = float(std_bp[j])
    _wandb_log(pretrain_log)

    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def _print_return_dist(name: str, returns_bp: np.ndarray) -> None:
    valid = returns_bp[np.isfinite(returns_bp)]
    if valid.size == 0:
        print(f"  {name} return dist: <empty>")
        return
    q = np.quantile(valid, [0.01, 0.5, 0.99])
    print(
        f"  {name} return bp: mean={valid.mean():.4f} std={valid.std():.4f} "
        f"q01={q[0]:.4f} q50={q[1]:.4f} q99={q[2]:.4f}  (n={valid.size})"
    )


def _per_horizon_label_offsets(
    seq_size: int, horizons: list[int], len_smooth: int
) -> list[int]:
    """Label-window offset for each horizon, in ``horizons`` order.

    offset_j = seq_size - min(len_smooth, h_j). Horizons >= len_smooth share
    a single offset (e.g. L=5 and [5, 10, 20] all -> seq_size - 5); a
    horizon < len_smooth (e.g. h=2 with L=5) gets a larger offset,
    so its head's labels must be aligned independently of the others. See
    ``_build_aligned_labels`` for how these per-column offsets are applied.
    With L=1 every horizon shares offset seq_size - 1 (decision tick =
    last row of the input window).
    """
    return [label_window_offset(seq_size, len_smooth, h) for h in horizons]


def _build_aligned_labels(
    returns_slice_bp: np.ndarray,
    seg_base: int,
    seg_len: int,
    seq_size: int,
    offsets: list[int],
) -> np.ndarray:
    """Per-horizon aligned label matrix for one train/val/test segment.

    Returns an ``(n_windows, H)`` array with ``n_windows = seg_len -
    seq_size + 1`` (matching the Dataset's ``max_start`` for the segment's
    features). For window ``i`` and horizon column ``j`` the label is
    ``returns_slice_bp[seg_base + offsets[j] + i, j]`` — i.e. the smoothed
    return anchored on the window's decision tick for that specific horizon.
    Positions with no source row are left NaN so the Dataset's any-horizon
    NaN tail cap drops windows that lack a full set of horizon labels.

    When all offsets are equal (every horizon >= LEN_SMOOTH) this reproduces
    the previous single-offset slicing exactly.
    """
    n_windows = max(0, seg_len - seq_size + 1)
    rows, H = returns_slice_bp.shape
    labels = np.full((n_windows, H), np.nan, dtype=np.float64)
    for j, off in enumerate(offsets):
        start = seg_base + off
        avail = min(n_windows, max(0, rows - start))
        if avail > 0:
            labels[:avail, j] = returns_slice_bp[start:start + avail, j]
    return labels


def _fit_per_horizon_alpha(
    train_pct: np.ndarray, horizons: list[int], fold_idx: int
) -> tuple[np.ndarray, np.ndarray]:
    """Per-horizon labelling alpha (mean |pct_change| on train).

    train_pct: (n_train, H). Returns (alpha_pct, alpha_bp), each (H,)."""
    h = len(horizons)
    alpha_pct = np.full(h, np.nan, dtype=np.float64)
    alpha_bp = np.full(h, np.nan, dtype=np.float64)
    for j in range(h):
        col = train_pct[:, j]
        finite = col[np.isfinite(col)]
        if finite.size == 0:
            raise RuntimeError(
                f"Fold {fold_idx}: no finite pct_change rows in training slice "
                f"for horizon {horizons[j]}. Window may be smaller than the "
                f"smoothing length."
            )
        alpha_pct[j] = float(np.abs(finite).mean())
        alpha_bp[j] = alpha_bp_from_train_pct(finite)
    return alpha_pct, alpha_bp


def _fit_per_horizon_target_stats(
    train_returns_bp: np.ndarray, horizons: list[int]
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Per-horizon target mean/std (bp), fit on the train slice only.

    train_returns_bp: (rows, H). Returns (mean_bp, std_bp, target_stats),
    where mean_bp/std_bp are (H,) vectors and target_stats is a dict keyed
    by ``h{horizon}`` for the meta JSON."""
    h = len(horizons)
    mean_bp = np.zeros(h, dtype=np.float64)
    std_bp = np.ones(h, dtype=np.float64)
    target_stats: dict = {}
    for j in range(h):
        st = fit_return_target_stats(train_returns_bp[:, j])
        mean_bp[j] = st["mean_bp"]
        std_bp[j] = st["std_bp"]
        target_stats[f"h{horizons[j]}"] = st
    return mean_bp, std_bp, target_stats


def _write_fold_parquet(
    *,
    model: Engine,
    fold: Fold,
    seq_size: int,
    ts: np.ndarray,
    full_raw: np.ndarray,
    horizons: list[int],
    out_path: str,
) -> None:
    """Read the Engine's post-test snapshot arrays and write a parquet.

    Multi-horizon: predictions/targets are (N, H); one
    ``true_return_bp_h{H}`` / ``pred_return_bp_h{H}`` column pair is written
    per horizon. The keying columns (fold_idx, global_idx, ts_ns, mid_price)
    are horizon-independent.

    Note: we read `last_test_*` (snapshots written at the end of
    on_test_epoch_end), NOT `test_predictions` etc. (cleared by that
    same hook). Lightning's test loop has already returned by the time
    this runs, so all data is final.
    """
    preds = np.atleast_2d(model.last_test_predictions.astype(np.float64))
    targets = np.atleast_2d(model.last_test_targets.astype(np.float64))
    if preds.shape[0] != model.last_test_global_indices.shape[0]:
        # atleast_2d on a 1-D (N,) array yields (1, N); transpose to (N, 1).
        preds = preds.T
        targets = targets.T
    gidx_first_tick = model.last_test_global_indices  # (N,)
    if gidx_first_tick.size == 0:
        raise RuntimeError(
            f"Fold {fold.idx}: Engine.last_test_global_indices is empty. "
            f"Did the test DataLoader yield 2-tuples instead of 3-tuples?"
        )
    # Decision time = last tick of the input window.
    gidx_decision = gidx_first_tick + (seq_size - 1)

    if gidx_decision.max() >= ts.shape[0]:
        raise RuntimeError(
            f"Fold {fold.idx}: decision idx {gidx_decision.max()} "
            f">= ts length {ts.shape[0]}"
        )

    ts_decision = ts[gidx_decision]
    mid_prices = (full_raw[gidx_decision, 0] + full_raw[gidx_decision, 2]) / 2.0

    cols = {
        "fold_idx": np.full(preds.shape[0], fold.idx, dtype=np.int32),
        "global_idx": gidx_decision.astype(np.int64),
        "ts_ns": ts_decision.astype(np.int64),
        "mid_price": mid_prices.astype(np.float64),
    }
    for j, h in enumerate(horizons):
        cols[f"true_return_bp_h{h}"] = targets[:, j]
        cols[f"pred_return_bp_h{h}"] = preds[:, j]
    df = pd.DataFrame(cols)
    df.to_parquet(out_path, index=False)

    summary = "  ".join(
        f"h{h}: pred_mean={df[f'pred_return_bp_h{h}'].mean():.4f} "
        f"dir_acc={(np.sign(df[f'true_return_bp_h{h}']) == np.sign(df[f'pred_return_bp_h{h}'])).mean():.3f}"
        for h in horizons
    )
    print(f"  wrote {out_path}\n    rows={len(df)}  {summary}")


def _write_baseline_parquet(
    *,
    train_returns_bp: np.ndarray,
    model: Engine,
    fold: Fold,
    seq_size: int,
    ts: np.ndarray,
    full_raw: np.ndarray,
    horizons: list[int],
    out_path: str,
    baseline_type: str,
) -> None:
    """Regression baseline: constant per-horizon train-mean (or zero) return.

    train_returns_bp: (rows, H). Writes the same per-horizon column layout
    as ``_write_fold_parquet`` so eval can slice baseline columns the same
    way as model columns."""
    targets = np.atleast_2d(model.last_test_targets.astype(np.float64))
    gidx_first_tick = model.last_test_global_indices
    if targets.shape[0] != gidx_first_tick.shape[0]:
        targets = targets.T
    gidx_decision = gidx_first_tick + (seq_size - 1)
    n = targets.shape[0]

    if baseline_type not in ("mean_return", "zero"):
        raise ValueError(
            f"baseline_type={baseline_type!r} for regression must be "
            f"'mean_return' or 'zero' (got legacy {baseline_type!r})"
        )

    ts_decision = ts[gidx_decision]
    mid_prices = (full_raw[gidx_decision, 0] + full_raw[gidx_decision, 2]) / 2.0
    cols = {
        "fold_idx": np.full(n, fold.idx, dtype=np.int32),
        "global_idx": gidx_decision.astype(np.int64),
        "ts_ns": ts_decision.astype(np.int64),
        "mid_price": mid_prices.astype(np.float64),
    }
    for j, h in enumerate(horizons):
        valid_train = train_returns_bp[:, j]
        valid_train = valid_train[np.isfinite(valid_train)]
        if valid_train.size == 0:
            raise RuntimeError(
                f"Fold {fold.idx}: empty valid train_returns_bp for horizon {h}"
            )
        if baseline_type == "mean_return":
            pred_bp = np.full(n, float(np.mean(valid_train)), dtype=np.float64)
        else:
            pred_bp = np.zeros(n, dtype=np.float64)
        cols[f"true_return_bp_h{h}"] = targets[:, j]
        cols[f"pred_return_bp_h{h}"] = pred_bp
    pd.DataFrame(cols).to_parquet(out_path, index=False)


def _write_fold_meta(
    *,
    fold: Fold,
    horizons: list[int],
    alpha_pct: np.ndarray,
    alpha_bp: np.ndarray,
    target_stats: dict,
    z_stats: ZScoreStats,
    label_offsets: dict,
    train_returns_bp: np.ndarray,
    val_returns_bp: np.ndarray,
    test_returns_bp: np.ndarray,
    epochs_run: int,
    best_val_loss: Optional[float],
    fit_secs: float,
    test_secs: float,
    last_ckpt_path: Optional[str],
    seed: int,
    fold_mode: str,
    test_output,
    out_path: str,
) -> None:
    def _ret_summary(arr):
        valid = arr[np.isfinite(arr)]
        if valid.size == 0:
            return {"mean_bp": 0.0, "std_bp": 0.0, "n_valid": 0}
        return {
            "mean_bp": float(valid.mean()),
            "std_bp": float(valid.std()),
            "n_valid": int(valid.size),
        }

    # Per-horizon dicts keyed by "h{H}" so eval can look up the alpha /
    # summaries for whichever horizon it is aggregating.
    alpha_pct_by_h = {f"h{h}": float(alpha_pct[j]) for j, h in enumerate(horizons)}
    alpha_bp_by_h = {f"h{h}": float(alpha_bp[j]) for j, h in enumerate(horizons)}
    train_summary_by_h = {
        f"h{h}": _ret_summary(train_returns_bp[:, j]) for j, h in enumerate(horizons)
    }
    val_summary_by_h = {
        f"h{h}": _ret_summary(val_returns_bp[:, j]) for j, h in enumerate(horizons)
    }
    test_summary_by_h = {
        f"h{h}": _ret_summary(test_returns_bp[:, j]) for j, h in enumerate(horizons)
    }

    meta = {
        "task": "regression",
        "fold": asdict(fold),
        "horizons": [int(h) for h in horizons],
        "seed": int(seed),
        "fold_mode": fold_mode,
        "alpha_from_train_pct": alpha_pct_by_h,
        "alpha_from_train_bp": alpha_bp_by_h,
        "label_window_offset": label_offsets,
        "target_stats": target_stats,
        "z_score_stats": z_stats.to_dict(),
        "train_return_summary": train_summary_by_h,
        "val_return_summary": val_summary_by_h,
        "test_return_summary": test_summary_by_h,
        "epochs_run": int(epochs_run),
        "best_val_loss": best_val_loss,
        "fit_secs": float(fit_secs),
        "test_secs": float(test_secs),
        "last_ckpt_path": last_ckpt_path,
        "test_output": [
            {k: (float(v) if hasattr(v, "__float__") else v) for k, v in d.items()}
            for d in (test_output or [])
        ],
    }
    with open(out_path, "w") as f:
        json.dump(meta, f, indent=2, default=str)
    print(f"  wrote {out_path}")
