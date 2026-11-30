import random
import warnings

warnings.filterwarnings("ignore")

import hydra
import numpy as np
import torch

import constants as cst
from config.config import Config
from constants import DatasetType
from preprocessing.btc import BTCDataBuilder
from run import run, run_wandb, sweep_init


@hydra.main(config_path="config", config_name="config")
def hydra_app(config: Config):
    set_reproducibility(config.experiment.seed)
    print("Using device: ", cst.DEVICE)
    if cst.DEVICE == "cpu":
        accelerator = "cpu"
    elif cst.DEVICE == "mps":
        accelerator = "mps"
    else:
        accelerator = "gpu"

    # The original repo set hidden_dim per-dataset here (FI_2010=144,
    # BTC=40, LOBSTER=46). After the strip only BTC remains, and the
    # config default for TLOB.hidden_dim is already 40, so no override
    # is needed.

    if config.dataset.type == DatasetType.BTC and not config.experiment.is_data_preprocessed:
        data_builder = BTCDataBuilder(
            data_dir=cst.DATA_DIR,
            date_trading_days=config.dataset.dates,
            split_rates=cst.SPLIT_RATES,
            sampling_type=config.dataset.sampling_type,
            sampling_time=config.dataset.sampling_time,
            source=config.dataset.source,
            local_binance_dir=config.dataset.local_binance_dir,
            local_binance_symbol=config.dataset.local_binance_symbol,
        )
        # Mode-aware preprocessing:
        #   single      -> train.npy / val.npy / test.npy (legacy 80/10/10)
        #   walkforward -> full_raw.npy / pct_change.npy / ts.npy (Phase 2)
        if config.experiment.mode == "walkforward":
            data_builder.prepare_save_walkforward()
        else:
            data_builder.prepare_save_datasets()

    if config.experiment.preprocess_only:
        print("experiment.preprocess_only=True: skipping training.")
        return

    # Mode-aware dispatch:
    #   walkforward       -> rolling train/val/test, writes per-fold parquet
    #   walkforward_eval  -> read-only; aggregates the parquets into metrics
    #   single (default)  -> legacy 80/10/10 train + test
    if config.experiment.mode == "walkforward":
        from run_walkforward import run_walkforward
        run_walkforward(config, accelerator)
        return
    if config.experiment.mode == "walkforward_eval":
        from run_walkforward_eval import run_walkforward_eval
        run_walkforward_eval(config)
        return

    if config.experiment.is_wandb:
        import wandb

        if config.experiment.is_sweep:
            sweep_config = sweep_init(config)
            sweep_id = wandb.sweep(sweep_config, project=cst.PROJECT_NAME, entity="")
            wandb.agent(sweep_id, run_wandb(config, accelerator), count=sweep_config["run_cap"])
        else:
            start_wandb = run_wandb(config, accelerator)
            start_wandb()
    else:
        run(config, accelerator)


def set_reproducibility(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)


def set_torch():
    torch.set_default_dtype(torch.float32)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    torch.autograd.set_detect_anomaly(False)
    torch.set_float32_matmul_precision("high")


if __name__ == "__main__":
    set_torch()
    hydra_app()
