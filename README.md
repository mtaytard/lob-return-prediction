# Return prediction from Bitcoin limit order book data

Code for the master's thesis *Deep Learning for Return Prediction using Limit Order Book Data: A Transformer-Based Approach* (Matteo Taytard, ETH Zürich). The model predicts short-horizon Bitcoin returns from 100 ms limit-order-book snapshots, under a walk-forward protocol that trains only on the past.

This repository is a fork of [Leonardo Berti's TLOB](https://github.com/LeonardoBerti00/TLOB) (MIT). The original model and the stock-trend classification pipeline are described in Berti and Kasneci, arXiv:2502.15757. The changes here turn that model into a continuous-return forecaster: smoothed and raw return targets, single- and multi-horizon heads, temporal-only or dual attention, Huber loss, and a warm walk-forward loop with optional pretraining.

Market data, checkpoints, and run outputs are not in this repository. Each machine keeps those under `TLOB_DATA_DIR` and `TLOB_CKPT_DIR`.

## Thesis

The write-up will be the arXiv preprint of the thesis. This line is the place to put that link once the preprint is live:

> Thesis: _arXiv link to be added._

## Setup

```sh
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

`requirements.txt` pins the CUDA 12.1 PyTorch wheel and `onnxruntime-gpu`. On a Mac or a CPU-only machine, install a matching `torch` build, replace `onnxruntime-gpu` with `onnxruntime`, and then install the rest of the file.

Weights & Biases is optional. Pass `experiment.is_wandb=false` to train without it. `constants.py` reads `WANDB_API` only when logging is turned on, and the key in the repository is empty.

## Data

`preprocessing/btc.py` builds the book from either source:

1. **Kaggle** (`dataset.source=tardis`, the default). The option keeps its upstream name, but it downloads the Kaggle dataset [`siavashraz/bitcoin-perpetualbtcusdtp-limit-order-book-data`](https://www.kaggle.com/datasets/siavashraz/bitcoin-perpetualbtcusdtp-limit-order-book-data) through `kagglehub`. You need a Kaggle account with API credentials configured, and the data is subject to the dataset's own terms.
2. **Local Binance parquet** (`dataset.source=local_binance_parquet`). Set `dataset.local_binance_dir` to a root laid out as `<root>/symbol=BTCUSDT/date=YYYY-MM-DD/part.parquet`. Each file holds one day of book snapshots with a `timestamp` column (Unix epoch in s, ms, µs, or ns, or a date string) and `asks[i].price`, `asks[i].amount`, `bids[i].price`, `bids[i].amount` for levels `i = 0..9`. Binance book data is not redistributed here; collect or license it yourself and convert it to this layout.

Walk-forward mode writes `full_raw.npy`, `pct_change.npy`, and `ts.npy`. The single-split mode writes `train.npy`, `val.npy`, and `test.npy`. Paths come from the environment:

| Variable | Default | Purpose |
|---|---|---|
| `TLOB_DATA_DIR` | `data` | Numpy arrays |
| `TLOB_CKPT_DIR` | `<DATA_DIR>/checkpoints` | Lightning checkpoints, forecasts, and `run_config.json` |

## Final configuration

The configuration reported as Final2 in the thesis is a single horizon of 5 snapshots (0.5 s), a smoothed target (`len_smooth=5`), dual attention, and warm-start walk-forward after 4320 minutes of pretraining. `fold_end` is exclusive.

```sh
python main.py model=tlob dataset=btc \
  dataset.dates="[2026-02-15, 2026-03-01]" \
  experiment.name=Final2 \
  experiment.mode=walkforward \
  experiment.is_data_preprocessed=true \
  experiment.include_ofi=false \
  experiment.seed=1 \
  experiment.horizons="[5]" \
  experiment.len_smooth=5 \
  experiment.fold_mode=warm_pretrain \
  experiment.train_minutes=30 \
  experiment.val_minutes=1 \
  experiment.test_minutes=1 \
  experiment.step_minutes=1 \
  experiment.fold_start=19259 \
  experiment.fold_end=19649 \
  experiment.walkforward_max_epochs=3 \
  experiment.pretrain_minutes=4320 \
  experiment.pretrain_val_minutes=20 \
  experiment.pretrain_max_epochs=30 \
  experiment.pretrain_early_stop_patience=5 \
  experiment.regression_loss=huber \
  experiment.huber_delta=1.0 \
  experiment.lr_scheduler=halving \
  experiment.is_wandb=false \
  model.hyperparameters_fixed.use_dual_attention=true \
  model.hyperparameters_fixed.hidden_dim=40 \
  hydra.job.chdir=false
```

Preprocess first whenever `experiment.is_data_preprocessed=false`. Artifacts for one seed land in `$TLOB_CKPT_DIR/TLOB/Final2/seed1/`, including `run_config.json`. A later run that reuses the name with a different model, loss, or window stops instead of mixing two experiments. `experiment.allow_run_overwrite=true` overrides that check. `fold_start` and `fold_end` are allowed to change, so a run can be resumed.

Evaluate the forecasts with the same name, seed, and horizons:

```sh
python main.py model=tlob dataset=btc \
  experiment.name=Final2 \
  experiment.mode=walkforward_eval \
  experiment.is_data_preprocessed=true \
  experiment.seed=1 \
  experiment.horizons="[5]" \
  experiment.len_smooth=5 \
  experiment.is_wandb=false \
  hydra.job.chdir=false
```

Mean and standard deviation across seeds:

```sh
python scripts/aggregate_seeds.py --name Final2
```

## Other arms

Baseline B0 is the raw target (`len_smooth=1`), horizon 10, temporal attention only, and no pretraining. `scripts/run_b0.slurm` and `scripts/run_b0_eval.slurm` submit that arm. `scripts/run_tlob_temporal_lob40.slurm` is the temporal-only ablation. `model.hyperparameters_fixed.use_dual_attention` switches the attention block, and `experiment.include_ofi` keeps or drops the order-flow-imbalance columns.

The Slurm scripts assume a GPU cluster with a virtualenv at `/scratch/$USER/venvs/tlob`. Replace `YOUR_HPC_ACCOUNT` before submitting. The same `python main.py ...` arguments run locally without Slurm.

## Layout

```
config/config.py                 Hydra config
constants.py                     Horizons, paths, device
main.py                          Entry point
run.py                           Single-split trainer
run_walkforward.py               Walk-forward return regression
run_walkforward_eval.py          Metrics over saved forecasts
models/tlob.py                   Transformer, dual or temporal attention
models/bin.py                    BiN normalization
models/engine.py                 Lightning module, loss, and checkpoints
preprocessing/btc.py             Book builder
preprocessing/dataset.py         Windows and the data module
preprocessing/walkforward.py     Fold splitter and fold-local scaling
utils/utils_data.py              Labels, scaling, order-flow imbalance
utils/run_manifest.py            Run directory and run_config.json
eval/metrics.py                  Regression and trading metrics
scripts/                         Seed aggregation, ablation check, Slurm jobs
```

## Citation

A BibTeX entry for the thesis will be added once the arXiv preprint is available.

The model this repository starts from:

```
@article{berti2025tlob,
  title={TLOB: A Novel Transformer Model with Dual Attention for Stock
         Price Trend Prediction with Limit Order Book Data},
  author={Berti, Leonardo and Kasneci, Gjergji},
  journal={arXiv preprint arXiv:2502.15757},
  year={2025}
}
```
