import mlflow
import mlflow.pytorch as mlp
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import tempfile, os, copy
import torch

from sklearn.metrics import (   
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix, balanced_accuracy_score,
)

from Training.Early_stopping import EarlyStopping

class TrainModel:

    def __init__(
        self, model, criterion, optimizer, train_loader, device,
        valid_loader, start_epoch, number_epochs, checkpoint_path,
        patience=5, min_delta=0.001, method="TimeMIL", threeshold = 0.5,
    ):
        super().__init__()
        self.model = model
        self.criterion = criterion
        self.optimizer = optimizer
        self.train_loader = train_loader
        self.device = device
        self.valid_loader = valid_loader
        self.start_epoch = start_epoch
        self.number_epochs = number_epochs
        self.checkpoint_path = checkpoint_path
        self.patience = patience
        self.min_delta = min_delta
        self.method = method
        self.threeshold = threeshold

    def _prepare(self, bag, label):
        if self.method == "mil":
            bag = bag.squeeze(0).unsqueeze(1).to(self.device)
            label = label.to(self.device).float().reshape(1)
        else:
            bag = bag.to(self.device)
            label = label.to(self.device).float().reshape(1, 1)
        return bag, label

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
        best_state = None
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
            best_val_metrics, best_val_labels, best_val_probs = self.evaluate(
                self.valid_loader, "validation", return_probs=True
            )
            best_val_loss = best_val_metrics["loss_validation"]
            best_epoch = self.start_epoch
            best_state = copy.deepcopy(self.model.state_dict())
            if early_stopping is not None:
                early_stopping(best_val_loss)

        for epoch in range(self.start_epoch, self.number_epochs):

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

            # 4. Track best model (deep copy, not a reference!)
            if val_metrics["loss_validation"] < best_val_loss:
                best_val_loss = val_metrics["loss_validation"]
                best_epoch = epoch + 1
                best_state = copy.deepcopy(self.model.state_dict())
                best_val_metrics = dict(val_metrics)
                best_val_probs = val_probs
                best_val_labels = val_labels

                # Save the same epoch used for the reported metrics and restored weights.
                checkpoint = {
                    "fold": fold,
                    "epoch": epoch + 1,
                    "train_loss": train_metrics["loss_training"],
                    "validation_loss": val_metrics["loss_validation"],
                    "optimizer_state_dict": self.optimizer.state_dict(),
                    "model_state_dict": self.model.state_dict(),
                }
                torch.save(checkpoint, self.checkpoint_path)
                print("Checkpoint saved!")

            if early_stopping is not None:
                early_stopping(val_metrics["loss_validation"])
                if early_stopping.early_stop:
                    print(f"Early stopping at epoch {epoch + 1}")
                    break

        # ---- After training, restore the BEST weights into self.model ----
        if best_state is not None:
            self.model.load_state_dict(best_state)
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
        }
    
