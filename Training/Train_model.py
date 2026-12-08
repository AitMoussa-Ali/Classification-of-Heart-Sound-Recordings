import mlflow
import mlflow.pytorch as mlp
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import copy
import os
import tempfile
from pathlib import Path
import torch

from sklearn.metrics import (   
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix, balanced_accuracy_score,
)

from Training.Early_stopping import EarlyStopping


def prepare_bag(bag, device, method):
    if method == "mil":
        bag = bag.squeeze(0).unsqueeze(1)
    return bag.to(device)


class TrainModel:

    def __init__(
        self, model, criterion, optimizer, train_loader, device,
        valid_loader, start_epoch, number_epochs, checkpoint_path,
        patience=5, min_delta=0.001, method="TimeMIL", threeshold = 0.5,
        *, scheduler: torch.optim.lr_scheduler.ReduceLROnPlateau | None = None,
        checkpoint_metadata=None,
    ):
        super().__init__()
        self.model = model
        self.criterion = criterion
        self.optimizer = optimizer
        if scheduler is not None and scheduler.optimizer is not optimizer:
            raise ValueError("The scheduler must use the trainer's optimizer.")
        self.scheduler = scheduler
        self.checkpoint_metadata = checkpoint_metadata
        self.train_loader = train_loader
        self.device = device
        self.valid_loader = valid_loader
        self.start_epoch = start_epoch
        self.number_epochs = number_epochs
        self.checkpoint_path = Path(checkpoint_path)
        self.last_checkpoint_path = self.checkpoint_path.with_suffix(".last.pt")
        self._resume_checkpoint = None
        self.patience = patience
        self.min_delta = min_delta
        self.method = method
        self.threeshold = threeshold

    def load_checkpoint(self, path, *, fold, reset_early_stopping=False):
        """Restore a last-epoch checkpoint or a legacy best checkpoint."""
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if checkpoint["fold"] != fold:
            raise ValueError(f"Checkpoint belongs to fold {checkpoint['fold']}, not fold {fold}.")
        optimizer_name = type(self.optimizer).__name__
        if checkpoint.get("optimizer_name", optimizer_name) != optimizer_name:
            raise ValueError("Build the same optimizer before resuming training.")

        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if self.scheduler is not None and "scheduler_state_dict" in checkpoint:
            self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        self.start_epoch = checkpoint["epoch"]
        self._resume_checkpoint = checkpoint
        if reset_early_stopping:
            self._resume_checkpoint.pop("early_stopping", None)
        return self.start_epoch

    @staticmethod 
    def _save_checkpoint(checkpoint, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
            temporary_path = Path(temporary.name)
        try:
            torch.save(checkpoint, temporary_path)
            os.replace(temporary_path, path)
        finally:
            temporary_path.unlink(missing_ok=True)

    def _checkpoint(self, fold, epoch, train_loss, validation_loss):
        checkpoint = {
            "fold": fold,
            "epoch": epoch,
            "train_loss": train_loss,
            "validation_loss": validation_loss,
            "optimizer_name": type(self.optimizer).__name__,
            "optimizer_state_dict": self.optimizer.state_dict(),
            "model_state_dict": self.model.state_dict(),
        }
        if self.scheduler is not None:
            checkpoint["scheduler_state_dict"] = self.scheduler.state_dict()
        if self.checkpoint_metadata is not None:
            checkpoint["validation"] = self.checkpoint_metadata
        return checkpoint

    def _prepare(self, bag, label):
        if self.method == "mil":
            label = label.to(self.device).float().reshape(1)
        else:
            label = label.to(self.device).float().reshape(1, 1)
        return prepare_bag(bag, self.device, self.method), label

    def train_mod(self):
        total_loss = 0.0
        self.model.train()
        for bag, label in self.train_loader:
            bag, label = self._prepare(bag, label)
            self.optimizer.zero_grad()
            logit = self.model(bag)
            loss = self.criterion(logit, label)
            loss.backward()
            self.optimizer.step()
            total_loss += loss.item()
        return total_loss / len(self.train_loader)

    @torch.no_grad()
    def evaluate(self, loader, dataset_name="validation", return_probs=False):
        total_loss = 0.0
        labels, probs = [], []
        self.model.eval()
        for bag, label in loader:
            bag, label = self._prepare(bag, label)
            logit = self.model(bag)
            loss = self.criterion(logit, label)
            prob = torch.sigmoid(logit)
            probs.append(prob.item())
            labels.append(int(label.item()))
            total_loss += loss.item()

        probs  = np.asarray(probs)
        labels = np.asarray(labels)
        y_pred = (probs >= self.threeshold).astype(np.int64)

        metrics = {
            f"loss_{dataset_name}": total_loss / len(loader),
            f"accuracy_{dataset_name}": accuracy_score(labels, y_pred),
            f"precision_{dataset_name}": precision_score(labels, y_pred, zero_division=0),
            f"precision_normal_{dataset_name}": precision_score(labels, y_pred, zero_division=0, pos_label=0),
            f"precision_abnormal_{dataset_name}": precision_score(labels, y_pred, zero_division=0, pos_label=1),
            f"recall_normal_{dataset_name}": recall_score(labels, y_pred, zero_division=0, pos_label=0),
            f"recall_abnormal_{dataset_name}": recall_score(labels, y_pred, zero_division=0, pos_label=1),
            f"f1_{dataset_name}": f1_score(labels, y_pred, zero_division=0),
            f"balanced_accuracy_{dataset_name}": balanced_accuracy_score(labels, y_pred),
        }
        # AUC safe for single-class batches
        metrics["roc_auc"] = (
            roc_auc_score(labels, probs)
            if len(np.unique(labels)) > 1 else float("nan")
        )

        cm = confusion_matrix(labels, y_pred, labels=[0, 1])
        tn, fp, fn, tp = cm.ravel()
        metrics["specificity_normal"] = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        metrics["specificity_abnormal"] = tp / (tp + fn) if (tp + fn) > 0 else 0.0

        if return_probs:
            return metrics, labels, probs
        return metrics

    def train_model(self, fold):
        loss_res_train, loss_res_validation = [], []
        best_val_loss = float("inf")
        best_checkpoint = None
        best_epoch = -1
        best_val_metrics = None
        best_val_probs = None
        best_val_labels = None

        early_stopping = None
        if self.patience is not None and self.min_delta is not None:
            early_stopping = EarlyStopping(
                patience=self.patience, min_delta=self.min_delta
            )

        if self.start_epoch > 0:
            resume = self._resume_checkpoint
            if resume is not None and resume["fold"] != fold:
                raise ValueError("Cannot train a different fold with a loaded checkpoint.")
            if resume is not None:
                best_checkpoint = resume.get("best_checkpoint") or resume
                self.model.load_state_dict(best_checkpoint["model_state_dict"])
            best_val_metrics, best_val_labels, best_val_probs = self.evaluate(
                self.valid_loader, "validation", return_probs=True
            )
            best_val_loss = best_val_metrics["loss_validation"]
            if best_checkpoint is None:
                # Existing callers may restore the model and optimizer themselves.
                best_checkpoint = copy.deepcopy(self._checkpoint(
                    fold, self.start_epoch, None, best_val_loss
                ))
            best_epoch = best_checkpoint["epoch"]
            if resume is not None or not self.checkpoint_path.exists():
                if self.checkpoint_metadata is not None:
                    best_checkpoint["validation"] = self.checkpoint_metadata
                self._save_checkpoint(best_checkpoint, self.checkpoint_path)
            if resume is not None:
                self.model.load_state_dict(resume["model_state_dict"])
            if early_stopping is not None:
                saved_stopping = resume.get("early_stopping") if resume is not None else None
                if saved_stopping is None:
                    early_stopping(best_val_loss)
                else:
                    early_stopping.best_loss = saved_stopping["best_loss"]
                    early_stopping.counter = saved_stopping["counter"]
                    early_stopping.early_stop = early_stopping.counter >= self.patience

        last_epoch = self.start_epoch

        for epoch in range(self.start_epoch, self.number_epochs):
            if early_stopping is not None and early_stopping.early_stop:
                print("Early stopping already reached. Reload with reset_early_stopping=True to continue.")
                break

            # 1. Train
            _ = self.train_mod()

            # 2. Evaluate both sets (returns metrics, labels, probs)
            
            train_metrics, train_labels, train_probs = self.evaluate(
                self.train_loader, "training", return_probs=True
            )
            loss_res_train.append(train_metrics["loss_training"])
            val_metrics, val_labels, val_probs = self.evaluate(
                self.valid_loader, "validation", return_probs=True
            )
            loss_res_validation.append(val_metrics["loss_validation"])

            # 3. MLflow — per-epoch time series
            mlflow.log_metrics(
                {f"train_{k}": v for k, v in train_metrics.items()},
                step=epoch + 1,
            )
            mlflow.log_metrics(
                {f"val_{k}": v for k, v in val_metrics.items()},
                step=epoch + 1,
            )
            if self.scheduler is not None:
                self.scheduler.step(val_metrics["loss_validation"])
                mlflow.log_metrics(
                    {f"next_lr_group_{i}": lr for i, lr in enumerate(self.scheduler.get_last_lr())},
                    step=epoch + 1,
                )

            print(
                f"Fold {fold} | ep {epoch+1}/{self.number_epochs} | "
                f"train_loss {train_metrics['loss_training']:.4f} | "
                f"train_prec {train_metrics['precision_training']:.4f} | "
                f"train_accuracy {train_metrics['accuracy_training']:.4f} | "
                f"train_recall_abnormal {train_metrics['recall_abnormal_training']:.4f} | "
                f"train_recall_normal {train_metrics['recall_normal_training']:.4f} | "
                f"val_loss {val_metrics['loss_validation']:.4f} | "
                f"val_prec {val_metrics['precision_validation']:.4f} | "
                f"val_accuracy {val_metrics['accuracy_validation']:.4f} | "
                f"val_recall_abnormal {val_metrics['recall_abnormal_validation']:.4f} | "
                f"val_recall_normal {val_metrics['recall_normal_validation']:.4f}"
            )

            last_epoch = epoch + 1
            checkpoint = self._checkpoint(
                fold, last_epoch, train_metrics["loss_training"], val_metrics["loss_validation"]
            )
            if val_metrics["loss_validation"] < best_val_loss:
                best_val_loss = val_metrics["loss_validation"]
                best_epoch = last_epoch
                best_checkpoint = copy.deepcopy(checkpoint)
                best_val_metrics = dict(val_metrics)
                best_val_probs = val_probs
                best_val_labels = val_labels

                self._save_checkpoint(best_checkpoint, self.checkpoint_path)
                print("Checkpoint saved!")

            if early_stopping is not None:
                early_stopping(val_metrics["loss_validation"])
                checkpoint["early_stopping"] = {
                    "best_loss": early_stopping.best_loss,
                    "counter": early_stopping.counter,
                }
            checkpoint["best_checkpoint"] = best_checkpoint
            self._save_checkpoint(checkpoint, self.last_checkpoint_path)
            if early_stopping is not None and early_stopping.early_stop:
                print(f"Early stopping at epoch {last_epoch}")
                break

        if best_checkpoint is not None:
            self.model.load_state_dict(best_checkpoint["model_state_dict"])
            print(f"Restored best model from epoch {best_epoch} "
                  f"(val_loss={best_val_loss:.4f})")

        return {
            "loss_res_train": loss_res_train,
            "loss_res_validation": loss_res_validation,
            "best_epoch": best_epoch,
            "best_val_loss": best_val_loss,
            "best_val_metrics": best_val_metrics,
            "best_val_labels": best_val_labels,
            "best_val_probs": best_val_probs,
            "last_epoch": last_epoch,
        }
    
