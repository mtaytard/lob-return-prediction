from typing import List
from hydra.core.config_store import ConfigStore
from dataclasses import dataclass, field
from constants import DatasetType, ModelType, SamplingType
from omegaconf import MISSING


@dataclass
class Model:
    hyperparameters_fixed: dict = MISSING
    hyperparameters_sweep: dict = MISSING
    type: ModelType = MISSING


@dataclass
class TLOB(Model):
    hyperparameters_fixed: dict = field(default_factory=lambda: {
        "num_layers": 4,
        "hidden_dim": 40,
        "num_heads": 1,
        "is_sin_emb": True,
        # False = temporal-attention-only (the one-pager baseline).
        # True = TLOB dual attention (temporal + feature layers).
        # Run directories are tagged so the two never collide.
        "use_dual_attention": False,
        "lr": 0.0001,
        "seq_size": 128,
    })
    hyperparameters_sweep: dict = field(default_factory=lambda: {
        "num_layers": [4, 6],
        "hidden_dim": [128, 256],
        "num_heads": [1],
        "is_sin_emb": [True],
        "lr": [0.0001],
        "seq_size": [128],
    })
    type: ModelType = ModelType.TLOB


@dataclass
class Dataset:
    type: DatasetType = MISSING
    dates: list = MISSING
    batch_size: int = MISSING


@dataclass
class BTC(Dataset):
    type: DatasetType = DatasetType.BTC
    dates: list = field(default_factory=lambda: ["2026-01-01", "2026-03-01"])
    sampling_type: SamplingType = SamplingType.NONE
    sampling_time: str = "100ms"
    source: str = "tardis"
    local_binance_dir: str = ""
    local_binance_symbol: str = "BTCUSDT"
    batch_size: int = 128
    # Kept as lists (rather than scalars) for symmetry with the original
    # multi-stock LOBSTER pipeline. For BTC there is only one "stock".
    training_stocks: list = field(default_factory=lambda: ["BTC"])
    testing_stocks: list = field(default_factory=lambda: ["BTC"])


@dataclass
class Experiment:
    # Identifier of the thesis test being run, e.g. "B0" for the baseline,
    # "B3_dual_attention" for an ablation arm. Becomes the run directory
    # ($TLOB_CKPT_DIR/TLOB/<name>/seed<S>/) holding that test's forecasts,
    # pretrain weights and eval outputs.
    #
    # Reusing a name with different settings is refused: the first run
    # writes run_config.json, and a later run whose identity differs stops
    # rather than silently mixing two tests in one folder. Pass
    # experiment.allow_run_overwrite=true to override deliberately.
    #
    # Empty falls back to the legacy derived name (dataset/seq/horizons/
    # seed/attention/features) so pre-existing runs stay reachable.
    name: str = ""
    allow_run_overwrite: bool = False

    preprocess_only: bool = False
    is_data_preprocessed: bool = False
    is_wandb: bool = True
    is_sweep: bool = False
    type: list = field(default_factory=lambda: ["TRAINING"])
    is_debug: bool = False
    checkpoint_reference: str = ""
    seed: int = 1
    # Walk-forward input columns. False keeps the classical 40 LOB
    # features (price/size × 10 levels) and drops trailing OFI columns
    # at load time — no re-preprocessing. True keeps whatever is in
    # full_raw.npy (40 + 10 OFI if the current builder wrote them).
    include_ofi: bool = False
    # Target smoothing window L (in LOB events). Training target is
    # (mean(mid over [t+h-L+1, t+h]) - mid_t) / mid_t, with L shrunk to
    # min(L, h). 1 = raw point-to-point return (B0). 5 = the historical
    # default used by every archived walk-forward run. Recomputed at load
    # from the book columns of full_raw.npy — no re-preprocessing.
    len_smooth: int = 5
    horizon: int = 10
    # Multi-horizon walk-forward regression: the model emits one return
    # prediction per horizon from a shared trunk (3-head). Used only when
    # mode=walkforward / walkforward_eval. Single-mode keeps `horizon`.
    horizons: list = field(default_factory=lambda: [5, 10, 20])
    max_epochs: int = 10
    dir_ckpt: str = "model.ckpt"
    # "AdamW" is the default for walk-forward / pretrain (decoupled weight
    # decay). "Adam" / "SGD" / "Lion" remain available for reproducibility
    # of older runs: experiment.optimizer=Adam
    optimizer: str = "AdamW"
    # L2 penalty used by AdamW (and Adam/SGD when those are selected).
    # 1e-4 is a mild starting point against early pretrain overfitting;
    # try 1e-3 if val still degrades while train keeps falling.
    weight_decay: float = 1e-4

    # --- Phase 2: walk-forward fields --------------------------------
    # "single" keeps the bit-for-bit reproducible 80/10/10 pipeline.
    # "walkforward" enables the rolling train/val/test loop.
    mode: str = "single"

    # Window sizes (used only when mode="walkforward").
    train_minutes: float = 30.0
    val_minutes: float = 5.0
    test_minutes: float = 1.0
    step_minutes: float = 1.0  # equal to test_minutes => contiguous OOS coverage

    # Fold orchestration knobs.
    fold_mode: str = "warm"           # "cold" | "warm" | "frozen" | "warm_pretrain"
    fold_start: int = 0               # for SLURM-timeout resumability
    fold_end: int = -1                # -1 means "all folds"
    # Per-fold epoch budget. Independent of single-mode `max_epochs` so the
    # two pipelines can have different defaults: walk-forward windows
    # (30 min of BTC ticks) are too small for many epochs without overfitting.
    walkforward_max_epochs: int = 3

    # --- fold_mode="warm_pretrain" -----------------------------------
    # Run ONE long initial training on the leading `pretrain_minutes`
    # window, then warm-start the rolling walk-forward from those weights
    # (each fold keeps updating them, exactly like fold_mode="warm").
    # Walk-forward folds whose TEST window would overlap the pretrain
    # window are skipped so every OOS prediction stays leakage-free.
    pretrain_minutes: float = 240.0        # leading window used only for pretraining
    pretrain_val_minutes: float = 20.0     # held-out tail of it, for early stopping
    pretrain_max_epochs: int = 30          # the "way longer" training budget

    # Forecast persistence (wired in sub-phase 2b).
    forecast_dir: str = ""   # empty => derived from dir_ckpt

    # Evaluation knobs (wired in sub-phase 2c).
    eval_dir: str = ""   # empty => <DIR_SAVED_MODEL>/TLOB/eval_h{horizon}
    regimes_file: str = ""
    baseline_type: str = "mean_return"  # regression: "mean_return" | "zero"

    # --- Walk-forward return regression (mode=walkforward) ---------------
    regression_loss: str = "huber"  # "huber" | "mse" | "l1"
    huber_delta: float = 1.0 # 2.0  # in normalized target units when loss=huber
    # |y|-weighted regression loss: per-element weight = 1 + alpha * |y|
    # (y in normalized units). 0.0 = plain unweighted loss
    huber_weight_alpha: float = 0.0 # can be overwright with experiment.huber_weight_alpha=...
    # Correlation loss term: total = base_loss + lambda * (1 - pearson),
    # with pearson computed per horizon over each batch. Pushes predictions
    # to co-move with targets (proxy for realization_bps). 0.0 = off.
    corr_loss_lambda: float = 0.0 # override with experiment.corr_loss_lambda=...

    # --- Learning-rate schedule ---------------------------------------
    # "halving": legacy behaviour — Engine.on_validation_epoch_end halves
    #            the LR whenever val_loss fails to improve by >= 0.002.
    #            Collapses the LR within ~5 epochs on plateaus; kept as
    #            the default for bit-for-bit reproducibility of old runs.
    #            This was the default in TLOB Paper
    # "cosine":  linear warmup for `lr_warmup_pct` of total steps, then
    #            cosine decay from lr to lr * lr_min_frac. Stepped per
    #            optimizer step. The manual halving is disabled.
    lr_scheduler: str = "halving"  # "halving" | "cosine" Change here to choose default scheduler
    lr_warmup_pct: float = 0.05    # fraction of total steps spent warming up
    lr_min_frac: float = 0.05      # final LR = lr * lr_min_frac
    # Early-stop patience for the pretrain phase (epochs). The legacy
    # constant was 5; with a smooth schedule the val loss improves in
    # smaller, steadier increments, so a larger patience lets the cosine
    # anneal play out instead of stopping at the first shallow plateau.
    pretrain_early_stop_patience: int = 5 # change here the default patience e.g 15 as tested
    return_thresholds_bp: list = field(
        default_factory=lambda: [0.5, 1.0, 2.0, 3.0, 5.0]
    )
    use_fold_alpha_as_threshold: bool = True
    # Net realization: round-trip cost in bp subtracted per executed trade.
    net_cost_per_trade_bp: float = 0.0


@dataclass
class Config:
    model: Model
    dataset: Dataset
    experiment: Experiment = field(default_factory=Experiment)
    defaults: List = field(default_factory=lambda: [
        {"hydra/job_logging": "disabled"},
        {"hydra/hydra_logging": "disabled"},
        {"model": "tlob"},
        {"dataset": "btc"},
        "_self_",
    ])


cs = ConfigStore.instance()
cs.store(name="config", node=Config)
# Hydra groups kept (with one option each) so the existing CLI contract
# `model=tlob dataset=btc` keeps working as used by the SLURM scripts.
cs.store(group="model", name="tlob", node=TLOB)
cs.store(group="dataset", name="btc", node=BTC)
