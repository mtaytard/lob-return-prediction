from lightning import LightningModule
import numpy as np
from sklearn.metrics import classification_report, precision_recall_curve
from torch import nn
import torch.nn.functional as F
import os
import torch

import wandb
from lion_pytorch import Lion
from torch_ema import ExponentialMovingAverage
from utils.utils_model import pick_model
import constants as cst

import json
import time
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


class Engine(LightningModule):
    def __init__(
        self,
        seq_size,
        horizon,
        max_epochs,
        model_type,
        is_wandb,
        experiment_type,
        lr,
        optimizer,
        dir_ckpt,
        num_features,
        dataset_type,
        num_layers=4,
        hidden_dim=256,
        num_heads=8,
        is_sin_emb=True,
        use_dual_attention=False,
        len_test_dataloader=None,
        task="classification",
        target_mean_bp=0.0,
        target_std_bp=1.0,
        regression_loss="huber",
        huber_delta=1.0,
        huber_weight_alpha=0.0,
        corr_loss_lambda=0.0,
        lr_scheduler="halving",
        lr_warmup_pct=0.05,
        lr_min_frac=0.05,
        weight_decay=0.0,
        horizons=None,
    ):
        super().__init__()
        self.task = task
        # Multi-horizon regression: `horizons` is the ordered list of
        # horizons the shared-trunk head predicts (one column per horizon).
        # target_mean_bp/target_std_bp are then per-horizon vectors so
        # _to_bp() denormalizes each column with its own stats. For
        # classification (single-mode) horizons is None and these stats
        # are unused scalars.
        self.horizons = list(horizons) if horizons is not None else None
        self.target_mean_bp = np.asarray(target_mean_bp, dtype=np.float32)
        self.target_std_bp = np.asarray(target_std_bp, dtype=np.float32)
        self.seq_size = seq_size
        self.dataset_type = dataset_type
        self.horizon = horizon
        self.max_epochs = max_epochs
        self.model_type = model_type
        self.num_heads = num_heads
        self.is_wandb = is_wandb
        self.len_test_dataloader = len_test_dataloader
        self.lr = lr
        # Kept as the optimizer *name* until configure_optimizers replaces
        # it with the torch.optim instance (legacy Engine pattern).
        self.optimizer = optimizer
        self.weight_decay = float(weight_decay)
        self.dir_ckpt = dir_ckpt
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.num_features = num_features
        # False = temporal-attention-only ablation (see models/tlob.py).
        self.use_dual_attention = bool(use_dual_attention)
        self.experiment_type = experiment_type
        if task == "regression":
            num_outputs = len(self.horizons) if self.horizons is not None else 1
        else:
            num_outputs = 3
        self.num_outputs = num_outputs
        self.model = pick_model(
            model_type,
            hidden_dim,
            num_layers,
            seq_size,
            num_features,
            num_heads,
            is_sin_emb,
            num_outputs=num_outputs,
            use_dual_attention=self.use_dual_attention,
        )
        self.ema = ExponentialMovingAverage(self.parameters(), decay=0.999)
        self.ema.to(cst.DEVICE)
        self.regression_loss = regression_loss
        self.huber_delta = float(huber_delta)
        # |y|-weighted regression loss: each element is weighted by
        # 1 + alpha * |y| (y in normalized target units), so larger true
        # moves contribute more to the loss. alpha=0 recovers the plain
        # unweighted loss exactly.
        self.huber_weight_alpha = float(huber_weight_alpha)
        # Correlation term: adds lambda * (1 - pearson(y_hat, y)) computed
        # per horizon over the batch, pushing predictions to co-move with
        # the targets (directly tied to realization_bps). lambda=0 keeps
        # the loss exactly as before.
        self.corr_loss_lambda = float(corr_loss_lambda)
        # LR schedule: "halving" = legacy manual val-loss-driven halving in
        # on_validation_epoch_end; "cosine" = warmup + cosine decay stepped
        # per optimizer step (manual halving disabled).
        if lr_scheduler not in ("halving", "cosine"):
            raise ValueError(f"lr_scheduler={lr_scheduler!r} must be 'halving' or 'cosine'")
        self.lr_scheduler_type = lr_scheduler
        self.lr_warmup_pct = float(lr_warmup_pct)
        self.lr_min_frac = float(lr_min_frac)
        if task == "regression":
            if regression_loss == "mse":
                self.loss_function = nn.MSELoss()
            elif regression_loss == "l1":
                self.loss_function = nn.L1Loss()
            else:
                self.loss_function = nn.HuberLoss(delta=self.huber_delta)
        else:
            self.loss_function = nn.CrossEntropyLoss()
        self.train_losses = []
        self.val_losses = []
        self.test_losses = []
        self.test_targets = []
        self.test_predictions = []
        self.test_proba = []
        # Walk-forward: when the test DataLoader yields 3-tuples
        # (x, y, global_idx) — see preprocessing.dataset.Dataset.return_index
        # — these row indices are collected here so the fold runner can
        # write a per-fold parquet keyed back to full_raw.npy. Empty in
        # single mode (test DataLoader yields 2-tuples).
        self.test_global_indices = []
        self.val_targets = []
        self.val_loss = np.inf
        self.val_predictions = []
        self.min_loss = np.inf
        self.save_hyperparameters()
        self.last_path_ckpt = None
        self.first_test = True
        self.test_mid_prices = []
        self.test_inference_time_s = 0.0
        self.test_inference_batches = 0
        self.test_inference_samples = 0
        
    def forward(self, x, batch_idx=None):
        output = self.model(x)
        return output
    
    def _predict(self, y_hat):
        # Regression: keep the (B, H) shape so multi-horizon targets align
        # column-for-column with the model's per-horizon outputs. The label
        # tensor from Dataset is (B, H) too (H=1 for single-horizon).
        return y_hat

    def _loss(self, y_hat, y):
        if self.task == "regression":
            # Each horizon target is normalized to unit variance per fold,
            # so an unweighted mean Huber/MSE over all (B, H) elements
            # weights the horizons equally.
            y = y.float()
            pred = self._predict(y_hat)
            if self.huber_weight_alpha > 0.0:
                loss = self._weighted_regression_loss(pred, y)
            else:
                loss = self.loss_function(pred, y)
            if self.corr_loss_lambda > 0.0:
                loss = loss + self.corr_loss_lambda * self._corr_loss(pred, y)
            return loss
        return self.loss_function(y_hat, y.long())

    def _corr_loss(self, y_hat, y, eps=1e-8):
        # 1 - mean per-horizon Pearson correlation over the batch. Both
        # tensors are (B, H); correlation is computed column-wise (one
        # value per horizon) and averaged, mirroring how val_pearson is
        # reported. In [0, 2]: 0 = perfectly correlated, 1 = uncorrelated.
        # Batch-level statistic, so it is meaningful only for reasonably
        # large batch sizes.
        if y_hat.dim() == 1:
            y_hat = y_hat[:, None]
            y = y[:, None]
        yh = y_hat - y_hat.mean(dim=0, keepdim=True)
        yy = y - y.mean(dim=0, keepdim=True)
        num = (yh * yy).sum(dim=0)
        den = yh.norm(dim=0) * yy.norm(dim=0) + eps
        corr = num / den
        return 1.0 - corr.mean()

    def _weighted_regression_loss(self, y_hat, y):
        # Weight each (B, H) element by 1 + alpha * |y| so large true moves
        # (in normalized units, i.e. multiples of the fold's target std)
        # dominate the objective. The weighted MEAN (dividing by w.sum()
        # rather than the element count) keeps the loss on the same scale
        # as the unweighted baseline regardless of alpha, so the absolute
        # thresholds in the val-loss LR schedule stay comparable.
        if self.regression_loss == "mse":
            per_elem = F.mse_loss(y_hat, y, reduction="none")
        elif self.regression_loss == "l1":
            per_elem = F.l1_loss(y_hat, y, reduction="none")
        else:
            per_elem = F.huber_loss(
                y_hat, y, delta=self.huber_delta, reduction="none"
            )
        weight = 1.0 + self.huber_weight_alpha * y.abs()
        return (weight * per_elem).sum() / weight.sum()

    def _to_bp(self, y_norm: torch.Tensor) -> np.ndarray:
        # target_std_bp/target_mean_bp are (H,) for regression; broadcasting
        # over the horizon axis denormalizes each column with its own stats.
        return (
            y_norm.detach().float().cpu().numpy() * self.target_std_bp + self.target_mean_bp
        )

    def training_step(self, batch, batch_idx):
        x, y = batch
        y_hat = self.forward(x)
        batch_loss = self._loss(y_hat, y)
        batch_loss_mean = batch_loss if self.task == "regression" else torch.mean(batch_loss)
        self.train_losses.append(batch_loss_mean.item())
        self.ema.update()
        if batch_idx % 1000 == 0:
            print(f'train loss: {sum(self.train_losses) / len(self.train_losses)}')
        return batch_loss_mean
    
    def on_train_epoch_start(self) -> None:
        print(f'learning rate: {self.optimizer.param_groups[0]["lr"]}')
    
    def validation_step(self, batch, batch_idx):
        x, y = batch
        # Validation: with EMA
        with self.ema.average_parameters():
            y_hat = self.forward(x)
            batch_loss = self._loss(y_hat, y)
            if self.task == "regression":
                pred = self._predict(y_hat)
                self.val_targets.append(self._to_bp(y))
                self.val_predictions.append(self._to_bp(pred))
                batch_loss_mean = batch_loss
            else:
                self.val_targets.append(y.cpu().numpy())
                self.val_predictions.append(y_hat.argmax(dim=1).cpu().numpy())
                batch_loss_mean = torch.mean(batch_loss)
            self.val_losses.append(float(batch_loss_mean.item()))
        return batch_loss_mean
        
    
    def test_step(self, batch, batch_idx):
        # Walk-forward passes 3-tuples (x, y, global_idx); single mode 2-tuples.
        # global_idx is the absolute row index of each window's FIRST tick in
        # the underlying full_raw.npy array.
        if len(batch) == 3:
            x, y, global_idx = batch
            self.test_global_indices.append(global_idx.cpu().numpy())
        else:
            x, y = batch
        mid_prices = ((x[:, 0, 0] + x[:, 0, 2]) // 2).cpu().numpy().flatten()
        self.test_mid_prices.append(mid_prices)
        batch_size = x.shape[0]
        # Test: with EMA
        if self.experiment_type == "TRAINING":
            with self.ema.average_parameters():
                self._sync_device_for_timing()
                start = time.perf_counter()
                y_hat = self.forward(x, batch_idx)
                self._sync_device_for_timing()
                self.test_inference_time_s += time.perf_counter() - start
                self.test_inference_batches += 1
                self.test_inference_samples += batch_size
                batch_loss = self._loss(y_hat, y)
                self._append_test_outputs(y_hat, y)
                batch_loss_mean = (
                    batch_loss if self.task == "regression" else torch.mean(batch_loss)
                )
                self.test_losses.append(float(batch_loss_mean.item()))
        else:
            self._sync_device_for_timing()
            start = time.perf_counter()
            y_hat = self.forward(x, batch_idx)
            self._sync_device_for_timing()
            self.test_inference_time_s += time.perf_counter() - start
            self.test_inference_batches += 1
            self.test_inference_samples += batch_size
            batch_loss = self._loss(y_hat, y)
            self._append_test_outputs(y_hat, y)
            batch_loss_mean = (
                batch_loss if self.task == "regression" else torch.mean(batch_loss)
            )
            self.test_losses.append(float(batch_loss_mean.item()))
        return batch_loss_mean

    def _append_test_outputs(self, y_hat, y):
        if self.task == "regression":
            pred = self._predict(y_hat)
            self.test_targets.append(self._to_bp(y))
            self.test_predictions.append(self._to_bp(pred))
        else:
            self.test_targets.append(y.cpu().numpy())
            self.test_predictions.append(y_hat.argmax(dim=1).cpu().numpy())
            self.test_proba.append(torch.softmax(y_hat, dim=1).cpu().numpy())

    def on_test_epoch_start(self) -> None:
        self.test_inference_time_s = 0.0
        self.test_inference_batches = 0
        self.test_inference_samples = 0
    
    def on_validation_epoch_start(self) -> None:
        loss = sum(self.train_losses) / len(self.train_losses)
        self.train_losses = []
        # Store train loss for combined plotting
        self.current_train_loss = loss
        print(f'Train loss on epoch {self.current_epoch}: {loss}')
        
    def on_validation_epoch_end(self) -> None:
        self.val_loss = sum(self.val_losses) / len(self.val_losses)
        self.val_losses = []
        
        # Model checkpointing (always) + legacy manual LR halving (only in
        # "halving" mode — in "cosine" mode the per-step scheduler owns the
        # LR and halving on top of it would collapse it twice as fast).
        halving = self.lr_scheduler_type == "halving"
        if self.val_loss < self.min_loss:
            # if the improvement is less than 0.002, we halve the learning rate
            if halving and self.val_loss - self.min_loss > -0.002:
                self.optimizer.param_groups[0]["lr"] /= 2
            self.min_loss = self.val_loss
            self.model_checkpointing(self.val_loss)
        elif halving:
            self.optimizer.param_groups[0]["lr"] /= 2
        
        # Log losses to wandb (both individually and in the same plot)
        self.log_losses_to_wandb(self.current_train_loss, self.val_loss)
        
        # Continue with regular Lightning logging for compatibility
        self.log("val_loss", self.val_loss)
        print(f'Validation loss on epoch {self.current_epoch}: {self.val_loss}')
        targets = np.concatenate(self.val_targets)
        predictions = np.concatenate(self.val_predictions)
        if self.task == "regression":
            if targets.ndim == 1:
                targets = targets[:, None]
                predictions = predictions[:, None]
            mse = float(np.mean((targets - predictions) ** 2))
            self.log("val_mse_bp", mse)
            horizons = self.horizons if self.horizons is not None else [self.horizon]
            pears = []
            for j, h in enumerate(horizons):
                t = targets[:, j]
                p = predictions[:, j]
                corr = _safe_pearson(t, p)
                dir_acc = float(np.mean(np.sign(t) == np.sign(p)))
                mse_h = float(np.mean((t - p) ** 2))
                pears.append(corr)
                self.log(f"val_mse_bp_h{h}", mse_h)
                self.log(f"val_pearson_h{h}", corr)
                self.log(f"val_directional_accuracy_h{h}", dir_acc)
                print(
                    f"val regression h{h}: mse_bp={mse_h:.6f} pearson={corr:.4f} "
                    f"dir_acc={dir_acc:.4f}"
                )
            self.log("val_pearson", float(np.nanmean(pears)))
        else:
            class_report = classification_report(
                targets, predictions, digits=4, output_dict=True
            )
            print(classification_report(targets, predictions, digits=4))
            self.log("val_f1_score", class_report["macro avg"]["f1-score"])
            self.log("val_accuracy", class_report["accuracy"])
            self.log("val_precision", class_report["macro avg"]["precision"])
            self.log("val_recall", class_report["macro avg"]["recall"])
        self.val_targets = []
        self.val_predictions = []
    
    def log_losses_to_wandb(self, train_loss, val_loss):
        """Log training and validation losses to wandb in the same plot."""
        if self.is_wandb:   
            # Log combined losses for a single plot
            wandb.log({
                "losses": {
                    "train": train_loss,
                    "validation": val_loss
                },
                "epoch": self.global_step
            })
    
    def on_test_epoch_end(self) -> None:
        targets = np.concatenate(self.test_targets)
        predictions = np.concatenate(self.test_predictions)
        predictions_path = os.path.join(
            cst.DIR_SAVED_MODEL, str(self.model_type), self.dir_ckpt, "predictions"
        )
        np.save(predictions_path, predictions)

        if self.task == "regression":
            if targets.ndim == 1:
                targets = targets[:, None]
                predictions = predictions[:, None]
            self._save_test_metrics_regression(targets, predictions)
            mse = float(np.mean((targets - predictions) ** 2))
            self.log("test_loss", sum(self.test_losses) / len(self.test_losses))
            self.log("test_mse_bp", mse)
            horizons = self.horizons if self.horizons is not None else [self.horizon]
            pears = []
            dirs = []
            for j, h in enumerate(horizons):
                t = targets[:, j]
                p = predictions[:, j]
                corr = _safe_pearson(t, p)
                dir_acc = float(np.mean(np.sign(t) == np.sign(p)))
                mse_h = float(np.mean((t - p) ** 2))
                pears.append(corr)
                dirs.append(dir_acc)
                self.log(f"test_mse_bp_h{h}", mse_h)
                self.log(f"test_pearson_h{h}", corr)
                self.log(f"test_directional_accuracy_h{h}", dir_acc)
                print(
                    f"test regression h{h}: mse_bp={mse_h:.6f} pearson={corr:.4f} "
                    f"dir_acc={dir_acc:.4f}"
                )
            self.log("test_pearson", float(np.nanmean(pears)))
            self.log("test_directional_accuracy", float(np.nanmean(dirs)))
            test_proba = np.empty((0, 3))
        else:
            class_report = classification_report(
                targets, predictions, digits=4, output_dict=True
            )
            self._save_test_metrics(class_report)
            print(classification_report(targets, predictions, digits=4))
            self.log("test_loss", sum(self.test_losses) / len(self.test_losses))
            self.log("f1_score", class_report["macro avg"]["f1-score"])
            self.log("accuracy", class_report["accuracy"])
            self.log("precision", class_report["macro avg"]["precision"])
            self.log("recall", class_report["macro avg"]["recall"])
            test_proba = np.concatenate(self.test_proba)
            precision, recall, _ = precision_recall_curve(
                targets, test_proba[:, 1], pos_label=1
            )
            self.plot_pr_curves(recall, precision, self.is_wandb)

        self.last_test_targets = targets
        self.last_test_predictions = predictions
        self.last_test_proba = test_proba
        self.last_test_global_indices = (
            np.concatenate(self.test_global_indices)
            if self.test_global_indices else np.array([], dtype=np.int64)
        )

        self.test_targets = []
        self.test_predictions = []
        self.test_losses = []
        self.test_proba = []
        self.test_global_indices = []
        self.first_test = False
        
    def configure_optimizers(self):
        # Original repo used eps=1 for DEEPLOB only; TLOB uses the default.
        # AdamW is preferred when weight_decay > 0 (decoupled decay); plain
        # Adam still accepts weight_decay for back-compat but couples it to
        # the adaptive moments.
        if self.optimizer == "AdamW":
            self.optimizer = torch.optim.AdamW(
                self.parameters(),
                lr=self.lr,
                weight_decay=self.weight_decay,
                eps=1e-8,
            )
        elif self.optimizer == "Adam":
            self.optimizer = torch.optim.Adam(
                self.parameters(),
                lr=self.lr,
                weight_decay=self.weight_decay,
                eps=1e-8,
            )
        elif self.optimizer == "SGD":
            self.optimizer = torch.optim.SGD(
                self.parameters(),
                lr=self.lr,
                momentum=0.9,
                weight_decay=self.weight_decay,
            )
        elif self.optimizer == "Lion":
            self.optimizer = Lion(
                self.parameters(), lr=self.lr, weight_decay=self.weight_decay
            )
        else:
            raise ValueError(
                f"optimizer={self.optimizer!r} must be one of "
                f"'AdamW', 'Adam', 'SGD', 'Lion'"
            )

        if self.lr_scheduler_type != "cosine":
            return self.optimizer

        # Warmup + cosine, stepped per optimizer step. Total steps come
        # from the Trainer (max_epochs * batches per epoch), so the anneal
        # spans the full configured budget; if EarlyStopping ends the run
        # sooner, the LR simply never reaches the floor — no harm done.
        total_steps = max(1, int(self.trainer.estimated_stepping_batches))
        warmup_steps = max(1, int(total_steps * self.lr_warmup_pct))
        min_frac = self.lr_min_frac

        def lr_lambda(step: int) -> float:
            if step < warmup_steps:
                return step / warmup_steps
            progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
            progress = min(1.0, progress)
            cos = 0.5 * (1.0 + np.cos(np.pi * progress))
            return min_frac + (1.0 - min_frac) * cos

        scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda)
        return {
            "optimizer": self.optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "step"},
        }
    
    def _define_log_metrics(self):
        wandb.define_metric("val_loss", summary="min")

    def model_checkpointing(self, loss):        
        if self.last_path_ckpt is not None:
            os.remove(self.last_path_ckpt)
        filename_ckpt = ("val_loss=" + str(round(loss, 3)) +
                             "_epoch=" + str(self.current_epoch) +
                             ".pt"
                             )
        path_ckpt = os.path.join(cst.DIR_SAVED_MODEL, str(self.model_type), self.dir_ckpt, "pt", filename_ckpt)
        
        # Save PyTorch checkpoint
        with self.ema.average_parameters():
            self.trainer.save_checkpoint(path_ckpt)
            
            # Save ONNX model
            onnx_dir = os.path.join(cst.DIR_SAVED_MODEL, str(self.model_type), self.dir_ckpt, "onnx")
            os.makedirs(onnx_dir, exist_ok=True)
            
            onnx_filename = ("val_loss=" + str(round(loss, 3)) +
                             "_epoch=" + str(self.current_epoch) +
                             ".onnx"
                            )
            onnx_path = os.path.join(onnx_dir, onnx_filename)
            
            # Create dummy input with appropriate shape
            dummy_input = torch.randn(1, self.seq_size, self.num_features, device=self.device)
            
            # Export to ONNX
            try:
                torch.onnx.export(
                    self.model,                  # model being run
                    dummy_input,                 # model input (or a tuple for multiple inputs)
                    onnx_path,                   # where to save the model
                    export_params=True,          # store the trained parameter weights inside the model file
                    opset_version=12,            # the ONNX version to export the model to
                    do_constant_folding=True,    # whether to execute constant folding for optimization
                    input_names=['input'],       # the model's input names
                    output_names=['output'],     # the model's output names
                    dynamic_axes={               # variable length axes
                        'input': {0: 'batch_size'},
                        'output': {0: 'batch_size'}
                    }
                )
            except Exception as e:
                print(f"Failed to export ONNX model: {e}")
        
        self.last_path_ckpt = path_ckpt  
        
    # def plot_pr_curves(self, recall, precision, is_wandb):
    #     plt.figure(figsize=(20, 10), dpi=80)
    #     plt.plot(recall, precision, label='Precision-Recall', color='black')
    #     plt.xlabel('Recall')
    #     plt.ylabel('Precision')
    #     plt.title('Precision-Recall Curve')
    #     if is_wandb:
    #         wandb.log({f"precision_recall_curve_{self.dataset_type}": wandb.Image(plt)})
    #     plt.savefig(cst.DIR_SAVED_MODEL + "/" + str(self.model_type) + "/" +f"precision_recall_curve_{self.dataset_type}.svg")
    #     #plt.show()
    #     plt.close()
    
    def plot_pr_curves(self, recall, precision, is_wandb):
        run_dir = self._run_dir()
        plt.figure(figsize=(20, 10), dpi=80)
        plt.plot(recall, precision, label="Precision-Recall", color="black")
        plt.xlabel("Recall")
        plt.ylabel("Precision")
        plt.title(f"Precision-Recall Curve h={self.horizon}")
        if is_wandb:
            wandb.log({f"precision_recall_curve_h{self.horizon}_{self.dataset_type}": wandb.Image(plt)})
        plt.savefig(os.path.join(run_dir, f"precision_recall_curve_h{self.horizon}_{self.dataset_type}.svg"))
        plt.close()


    def _run_dir(self):
        run_dir = os.path.join(cst.DIR_SAVED_MODEL, str(self.model_type), self.dir_ckpt)
        os.makedirs(run_dir, exist_ok=True)
        return run_dir

    def _save_test_metrics_regression(self, targets_bp, predictions_bp):
        if targets_bp.ndim == 1:
            targets_bp = targets_bp[:, None]
            predictions_bp = predictions_bp[:, None]
        horizons = self.horizons if self.horizons is not None else [self.horizon]
        mean_bp = np.ravel(self.target_mean_bp)
        std_bp = np.ravel(self.target_std_bp)
        per_horizon = {}
        for j, h in enumerate(horizons):
            t = targets_bp[:, j]
            p = predictions_bp[:, j]
            per_horizon[f"h{h}"] = {
                "horizon": int(h),
                "mse_bp": float(np.mean((t - p) ** 2)),
                "mae_bp": float(np.mean(np.abs(t - p))),
                "pearson": _safe_pearson(t, p),
                "directional_accuracy": float(np.mean(np.sign(t) == np.sign(p))),
                "target_mean_bp": float(mean_bp[j]) if mean_bp.size > j else None,
                "target_std_bp": float(std_bp[j]) if std_bp.size > j else None,
            }
        metrics = {
            "dataset": self.dataset_type,
            "model": self.model_type,
            "horizons": [int(h) for h in horizons],
            "task": "regression",
            "per_horizon": per_horizon,
            "inference": {
                "total_time_ms": self.test_inference_time_s * 1000.0,
                "num_batches": int(self.test_inference_batches),
                "num_samples": int(self.test_inference_samples),
            },
        }
        tag = cst.format_horizons(horizons)
        metrics_path = os.path.join(self._run_dir(), f"test_metrics_h{tag}.json")
        with open(metrics_path, "w") as f:
            json.dump(metrics, f, indent=2)

    def _save_test_metrics(self, class_report):
        inference_total_ms = self.test_inference_time_s * 1000.0
        inference_ms_per_batch = (
            inference_total_ms / self.test_inference_batches if self.test_inference_batches > 0 else None
        )
        inference_ms_per_sample = (
            inference_total_ms / self.test_inference_samples if self.test_inference_samples > 0 else None
        )
        inference_samples_per_s = (
            self.test_inference_samples / self.test_inference_time_s if self.test_inference_time_s > 0 else None
        )
        metrics = {
            "dataset": self.dataset_type,
            "model": self.model_type,
            "horizon": int(self.horizon),
            "macro_precision": class_report["macro avg"]["precision"],
            "macro_recall": class_report["macro avg"]["recall"],
            "macro_f1": class_report["macro avg"]["f1-score"],
            "accuracy": class_report["accuracy"],
            "per_class": {
                "up": class_report["0"],
                "stationary": class_report["1"],
                "down": class_report["2"],
            },
            "inference": {
                "total_time_ms": inference_total_ms,
                "num_batches": int(self.test_inference_batches),
                "num_samples": int(self.test_inference_samples),
                "mean_time_per_batch_ms": inference_ms_per_batch,
                "mean_time_per_sample_ms": inference_ms_per_sample,
                "throughput_samples_per_s": inference_samples_per_s,
            },
        }

        metrics_path = os.path.join(self._run_dir(), f"test_metrics_h{self.horizon}.json")
        with open(metrics_path, "w") as f:
            json.dump(metrics, f, indent=2)

    def _sync_device_for_timing(self):
        if torch.cuda.is_available() and self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        
def _safe_pearson(a: np.ndarray, b: np.ndarray) -> float:
    if a.size < 2:
        return float("nan")
    if np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])

