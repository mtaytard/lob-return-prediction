import os

import lightning as L
import omegaconf
import torch
import wandb
from lightning.pytorch.callbacks import TQDMProgressBar
from lightning.pytorch.callbacks.early_stopping import EarlyStopping
from lightning.pytorch.loggers import WandbLogger

import constants as cst
from config.config import Config
from models.engine import Engine
from preprocessing.btc import btc_load
from preprocessing.dataset import Dataset, DataModule

# omegaconf ListConfig appears in saved Lightning hyperparameters; make
# torch.load happy when reloading checkpoints under weights_only=True.
torch.serialization.add_safe_globals([omegaconf.listconfig.ListConfig])


def run(config: Config, accelerator):
    """Entry point used when wandb is disabled (the SLURM job's path)."""
    seq_size = config.model.hyperparameters_fixed["seq_size"]
    dataset = config.dataset.type.value
    horizon = config.experiment.horizon
    seed = config.experiment.seed
    tag = cst.attention_tag(
        config.model.hyperparameters_fixed.get("use_dual_attention", False)
    )
    config.experiment.dir_ckpt = (
        f"{dataset}_seq_size_{seq_size}_horizon_{horizon}_seed_{seed}{tag}"
    )

    trainer = L.Trainer(
        accelerator=accelerator,
        precision=cst.PRECISION,
        max_epochs=config.experiment.max_epochs,
        callbacks=[
            EarlyStopping(monitor="val_loss", mode="min", patience=1, verbose=True, min_delta=0.002),
            TQDMProgressBar(refresh_rate=100),
        ],
        num_sanity_val_steps=0,
        detect_anomaly=False,
        profiler=None,
        check_val_every_n_epoch=1,
    )
    train(config, trainer)


def train(config: Config, trainer: L.Trainer, run=None):
    """Build BTC datasets, instantiate (or reload) a TLOB Engine, then fit/test."""
    print_setup(config)
    dataset_type = config.dataset.type.value
    seq_size = config.model.hyperparameters_fixed["seq_size"]
    horizon = config.experiment.horizon
    model_type = config.model.type
    checkpoint_ref = config.experiment.checkpoint_reference
    checkpoint_path = os.path.join(cst.DIR_SAVED_MODEL, model_type.value, checkpoint_ref)

    # ---- Data ------------------------------------------------------------
    train_input, train_labels = btc_load(cst.DATA_DIR + "/BTC/train.npy", cst.LEN_SMOOTH, horizon, seq_size)
    val_input, val_labels = btc_load(cst.DATA_DIR + "/BTC/val.npy", cst.LEN_SMOOTH, horizon, seq_size)
    test_input, test_labels = btc_load(cst.DATA_DIR + "/BTC/test.npy", cst.LEN_SMOOTH, horizon, seq_size)

    train_set = Dataset(train_input, train_labels, seq_size)
    val_set = Dataset(val_input, val_labels, seq_size)
    test_set = Dataset(test_input, test_labels, seq_size)

    if config.experiment.is_debug:
        train_set.length = 1000
        val_set.length = 1000
        test_set.length = 10000

    data_module = DataModule(
        train_set=train_set,
        val_set=val_set,
        test_set=test_set,
        batch_size=config.dataset.batch_size,
        test_batch_size=config.dataset.batch_size * 4,
        num_workers=4,
    )
    test_loaders = [data_module.test_dataloader()]

    # ---- Class-balance sanity print -------------------------------------
    counts_train = torch.unique(train_labels, return_counts=True)
    counts_val = torch.unique(val_labels, return_counts=True)
    counts_test = torch.unique(test_labels, return_counts=True)
    print()
    print("Train set shape: ", train_input.shape)
    print("Val set shape: ", val_input.shape)
    print("Test set shape: ", test_input.shape)
    print(
        f"Classes distribution in train set: up {(counts_train[1][0].item()/train_labels.shape[0]):.2f} "
        f"stat {(counts_train[1][1].item()/train_labels.shape[0]):.2f} "
        f"down {(counts_train[1][2].item()/train_labels.shape[0]):.2f} "
    )
    print(
        f"Classes distribution in val set: up {(counts_val[1][0].item()/val_labels.shape[0]):.2f} "
        f"stat {(counts_val[1][1].item()/val_labels.shape[0]):.2f} "
        f"down {(counts_val[1][2].item()/val_labels.shape[0]):.2f} "
    )
    print(
        f"Classes distribution in test set: up {(counts_test[1][0].item()/test_labels.shape[0]):.2f} "
        f"stat {(counts_test[1][1].item()/test_labels.shape[0]):.2f} "
        f"down {(counts_test[1][2].item()/test_labels.shape[0]):.2f} "
    )
    print()

    # ---- Model: fresh or reloaded from checkpoint -----------------------
    experiment_type = config.experiment.type
    if "FINETUNING" in experiment_type or "EVALUATION" in experiment_type:
        if checkpoint_ref == "":
            raise ValueError(
                "experiment.type contains FINETUNING/EVALUATION but "
                "experiment.checkpoint_reference is empty."
            )
        checkpoint = torch.load(checkpoint_path, map_location=cst.DEVICE, weights_only=True)
        print("Loading model from checkpoint: ", checkpoint_ref)
        hp = checkpoint["hyper_parameters"]
        model = Engine.load_from_checkpoint(
            checkpoint_path,
            seq_size=hp["seq_size"],
            horizon=hp["horizon"],
            max_epochs=hp["max_epochs"],
            model_type=hp["model_type"],
            is_wandb=config.experiment.is_wandb,
            experiment_type=experiment_type,
            lr=hp["lr"],
            optimizer=hp["optimizer"],
            weight_decay=hp.get("weight_decay", 0.0),
            dir_ckpt=hp["dir_ckpt"],
            hidden_dim=hp["hidden_dim"],
            num_layers=hp["num_layers"],
            num_features=train_input.shape[1],
            dataset_type=dataset_type,
            num_heads=hp["num_heads"],
            is_sin_emb=hp["is_sin_emb"],
            use_dual_attention=hp.get("use_dual_attention", False),
            map_location=cst.DEVICE,
            len_test_dataloader=len(test_loaders[0]),
        )
    else:
        model = Engine(
            seq_size=seq_size,
            horizon=horizon,
            max_epochs=config.experiment.max_epochs,
            model_type=config.model.type.value,
            is_wandb=config.experiment.is_wandb,
            experiment_type=experiment_type,
            lr=config.model.hyperparameters_fixed["lr"],
            optimizer=config.experiment.optimizer,
            weight_decay=config.experiment.weight_decay,
            dir_ckpt=config.experiment.dir_ckpt,
            hidden_dim=config.model.hyperparameters_fixed["hidden_dim"],
            num_layers=config.model.hyperparameters_fixed["num_layers"],
            num_features=train_input.shape[1],
            dataset_type=dataset_type,
            num_heads=config.model.hyperparameters_fixed["num_heads"],
            is_sin_emb=config.model.hyperparameters_fixed["is_sin_emb"],
            use_dual_attention=config.model.hyperparameters_fixed.get(
                "use_dual_attention", False
            ),
            len_test_dataloader=len(test_loaders[0]),
        )

    print("total number of parameters: ", sum(p.numel() for p in model.parameters()))
    train_dataloader, val_dataloader = data_module.train_dataloader(), data_module.val_dataloader()

    # ---- Fit + test (or just test) --------------------------------------
    if "TRAINING" in experiment_type or "FINETUNING" in experiment_type:
        trainer.fit(model, train_dataloader, val_dataloader)
        best_model_path = model.last_path_ckpt
        print("Best model path: ", best_model_path)
        try:
            best_model = Engine.load_from_checkpoint(best_model_path, map_location=cst.DEVICE)
        except Exception:
            print("no checkpoints has been saved, selecting the last model")
            best_model = model
        best_model.experiment_type = "EVALUATION"
        for test_dataloader in test_loaders:
            output = trainer.test(best_model, test_dataloader)
            if run is not None:
                run.log({"f1 BTC": output[0]["f1_score"]}, commit=False)
    else:
        for test_dataloader in test_loaders:
            output = trainer.test(model, test_dataloader)
            if run is not None:
                run.log({"f1 BTC": output[0]["f1_score"]}, commit=False)


def run_wandb(config: Config, accelerator):
    def wandb_sweep_callback():
        wandb_logger = WandbLogger(
            project=cst.PROJECT_NAME, log_model=False, save_dir=cst.DIR_SAVED_MODEL
        )
        run_name = None
        if not config.experiment.is_sweep:
            run_name = ""
            for param in config.model.keys():
                value = config.model[param]
                if param == "hyperparameters_sweep":
                    continue
                if type(value) == omegaconf.dictconfig.DictConfig:
                    for key in value.keys():
                        run_name += str(key[:2]) + "_" + str(value[key]) + "_"
                else:
                    run_name += str(param[:2]) + "_" + str(value.value) + "_"

        run = wandb.init(project=cst.PROJECT_NAME, name=run_name, entity="")

        if config.experiment.is_sweep:
            model_params = run.config
        else:
            model_params = config.model.hyperparameters_fixed
        wandb_instance_name = ""
        for param in config.model.hyperparameters_fixed.keys():
            if param in model_params:
                config.model.hyperparameters_fixed[param] = model_params[param]
                wandb_instance_name += str(param) + "_" + str(model_params[param]) + "_"

        run.name = wandb_instance_name
        seq_size = config.model.hyperparameters_fixed["seq_size"]
        horizon = config.experiment.horizon
        dataset = config.dataset.type.value
        seed = config.experiment.seed
        tag = cst.attention_tag(
            config.model.hyperparameters_fixed.get("use_dual_attention", False)
        )
        config.experiment.dir_ckpt = (
            f"{dataset}_seq_size_{seq_size}_horizon_{horizon}_seed_{seed}{tag}"
        )
        wandb_instance_name = config.experiment.dir_ckpt

        trainer = L.Trainer(
            accelerator=accelerator,
            precision=cst.PRECISION,
            max_epochs=config.experiment.max_epochs,
            callbacks=[
                EarlyStopping(monitor="val_loss", mode="min", patience=1, verbose=True, min_delta=0.002),
                TQDMProgressBar(refresh_rate=1000),
            ],
            num_sanity_val_steps=0,
            logger=wandb_logger,
            detect_anomaly=False,
            check_val_every_n_epoch=1,
        )

        run.log({"model": config.model.type.value}, commit=False)
        run.log({"dataset": config.dataset.type.value}, commit=False)
        run.log({"seed": config.experiment.seed}, commit=False)
        train(config, trainer, run)
        run.finish()

    return wandb_sweep_callback


def sweep_init(config: Config):
    wandb.login("")  # put your wandb key here
    parameters = {}
    for key in config.model.hyperparameters_sweep.keys():
        parameters[key] = {"values": list(config.model.hyperparameters_sweep[key])}
    sweep_config = {
        "method": "grid",
        "metric": {"goal": "minimize", "name": "val_loss"},
        "early_terminate": {"type": "hyperband", "min_iter": 3, "eta": 1.5},
        "run_cap": 100,
        "parameters": {**parameters},
    }
    return sweep_config


def print_setup(config: Config):
    print("Model type: ", config.model.type)
    print("Dataset: ", config.dataset.type)
    print("Seed: ", config.experiment.seed)
    print("Sequence size: ", config.model.hyperparameters_fixed["seq_size"])
    print(
        "Attention: ",
        "dual" if config.model.hyperparameters_fixed.get("use_dual_attention", False)
        else "temporal-only",
    )
    print("Horizon: ", config.experiment.horizon)
    print("Is data preprocessed: ", config.experiment.is_data_preprocessed)
    print("Is wandb: ", config.experiment.is_wandb)
    print("Is sweep: ", config.experiment.is_sweep)
    print(config.experiment.type)
    print("Is debug: ", config.experiment.is_debug)
