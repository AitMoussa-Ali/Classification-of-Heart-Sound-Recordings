import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import mlflow
import mlflow.pytorch
import numpy as np
import pandas as pd
import seaborn as sns
from mlflow.models import ModelSignature
from mlflow.types import Schema, TensorSpec
from sklearn.metrics import confusion_matrix, roc_curve

from Training.Train_model import prepare_bag


def _show_figure(fig, name):
    mlflow.log_figure(fig, name)
    plt.show()
    plt.close(fig)


def log_fold_results(trainer, results, fold, valid_idx, valid_labels, start_epoch, *, model_code=None):
    best_metrics = results["best_val_metrics"]
    best_epoch = results["best_epoch"]
    labels, probs = results["best_val_labels"], results["best_val_probs"]
    np.testing.assert_array_equal(labels, valid_labels)
    mlflow.log_metrics({f"best_{name}": value for name, value in best_metrics.items()})
    mlflow.log_metric("best_epoch", best_epoch)

    epochs = range(start_epoch + 1, start_epoch + 1 + len(results["loss_res_train"]))
    if epochs:
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(epochs, results["loss_res_train"], label="Train loss")
        ax.plot(epochs, results["loss_res_validation"], label="Validation loss")
        ax.axvline(best_epoch, linestyle="--", color="green", label=f"Best epoch ({best_epoch})")
        ax.set(xlabel="Epoch", ylabel="Loss", title=f"Loss curves — fold {fold}")
        ax.legend()
        ax.grid(alpha=0.3)
        _show_figure(fig, "loss_curves.png")

    if np.unique(labels).size > 1:
        fpr, tpr, _ = roc_curve(labels, probs)
        fig, ax = plt.subplots(figsize=(5, 5))
        ax.plot(fpr, tpr, label=f"AUC = {best_metrics['roc_auc']:.4f}")
        ax.plot([0, 1], [0, 1], "k--", alpha=0.5)
        ax.set(xlabel="False positive rate", ylabel="True positive rate", title=f"Validation ROC — fold {fold}")
        ax.legend()
        _show_figure(fig, "roc_curve.png")

    matrix = confusion_matrix(labels, probs >= trainer.threeshold, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(4, 4))
    sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues", ax=ax,
                xticklabels=["Normal", "Abnormal"], yticklabels=["Normal", "Abnormal"])
    ax.set(xlabel="Predicted", ylabel="True", title=f"Confusion matrix — fold {fold}")
    _show_figure(fig, "confusion_matrix.png")

    predictions = pd.DataFrame({
        "development_index": valid_idx, "fold": fold, "label": labels, "probability": probs,
    })
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        np.save(directory / "val_probs.npy", probs)
        np.save(directory / "val_labels.npy", labels)
        predictions.to_csv(directory / "val_predictions.csv", index=False)
        mlflow.log_artifacts(tmp, artifact_path="predictions")

    if model_code is not None:
        input_example = prepare_bag(next(iter(trainer.valid_loader))[0], "cpu", trainer.method).numpy()
        signature = ModelSignature(
            inputs=Schema([TensorSpec(np.dtype("float32"), (-1, -1, input_example.shape[-1]))]),
            outputs=Schema([TensorSpec(np.dtype("float32"), (-1,) if trainer.method == "mil" else (-1, 1))]),
        )
        mlflow.pytorch.log_model(
            pytorch_model=trainer.model.cpu(), name="model", input_example=input_example,
            signature=signature, serialization_format="pickle", code_paths=[str(model_code)],
        )
