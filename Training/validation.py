import json

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve

from Data_pre_processing.Build_dataset import build_data_loaders
from Training.Train_model import prepare_bag


SUMMARY_METRICS = (
    "accuracy", "sensitivity", "specificity", "precision",
    "f1", "balanced_accuracy", "roc_auc",
)


def fold_metadata(settings, valid_idx, labels, threshold, pos_weight):
    return {
        "settings": settings,
        "validation_indices": valid_idx.tolist(),
        "validation_labels": labels[valid_idx].astype(int).tolist(),
        "threshold": float(threshold),
        "pos_weight": float(pos_weight),
    }


def _validate_checkpoint(path, checkpoint, fold, settings, valid_idx, labels):
    if checkpoint["fold"] != fold:
        raise ValueError(f"{path.name}: expected fold {fold}, got {checkpoint['fold']}.")
    best = checkpoint.get("best_checkpoint") or checkpoint
    metadata = checkpoint.get("validation") or best.get("validation")
    if metadata is None:
        manifest_path = path.parent / "validation.json"
        if manifest_path.is_file():
            metadata = json.loads(manifest_path.read_text(encoding="utf-8")).get(str(fold))
        if metadata is None or metadata["epoch"] != best["epoch"]:
            raise ValueError(f"{path.name}: no matching validation metadata.")
    if metadata["settings"] != settings:
        raise ValueError(f"{path.name}: saved split or preprocessing differs from current settings.")
    if (metadata["validation_indices"] != valid_idx.tolist()
            or metadata["validation_labels"] != labels[valid_idx].astype(int).tolist()):
        raise ValueError(f"{path.name}: validation indices or labels have changed.")
    return metadata


def resume_fold(trainer, fold, settings, valid_idx, labels):
    """Return the restored epoch, or zero when this fold has no checkpoint."""
    path = trainer.last_checkpoint_path
    if not path.is_file():
        path = trainer.checkpoint_path
        if not path.exists():
            return 0
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    _validate_checkpoint(path, checkpoint, fold, settings, valid_idx, labels)
    return trainer.load_checkpoint(path, fold=fold)


def threshold_metrics(labels, probabilities, threshold):
    tn, fp, fn, tp = confusion_matrix(labels, probabilities >= threshold, labels=[0, 1]).ravel()
    sensitivity = tp / (tp + fn)
    specificity = tn / (tn + fp)
    return {
        "threshold": threshold, "accuracy": (tp + tn) / len(labels),
        "sensitivity": sensitivity, "specificity": specificity,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "f1": 2 * tp / (2 * tp + fp + fn),
        "balanced_accuracy": (sensitivity + specificity) / 2,
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
    }


def evaluate_checkpoints(directory, build_model, dataset, folds, labels, settings, device, method):
    """Evaluate the saved best epoch of each available fold on its own validation set."""
    rows = []
    predictions = {}
    for fold, (train_idx, valid_idx) in enumerate(folds):
        path = directory / f"fold{fold}.pt"
        if not path.is_file():
            continue
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        metadata = _validate_checkpoint(path, checkpoint, fold, settings, valid_idx, labels)
        state = checkpoint["model_state_dict"]
        model = build_model(state)
        model.load_state_dict(state, strict=True)
        model.to(device).eval()
        _, valid_loader = build_data_loaders(dataset, train_idx, valid_idx)
        with torch.inference_mode():
            probs = np.asarray([
                model(prepare_bag(bag, device, method)).sigmoid().item()
                for bag, _ in valid_loader
            ])
        fold_labels = labels[valid_idx]
        if not np.isfinite(probs).all():
            raise ValueError(f"{path.name}: validation probabilities contain non-finite values.")
        if np.unique(fold_labels).size != 2:
            raise ValueError(f"{path.name}: validation must contain both classes.")
        rows.append({
            "fold": fold, "checkpoint": path.name, "best_epoch": checkpoint["epoch"],
            "pos_weight": metadata["pos_weight"], "validation_loss": checkpoint["validation_loss"],
            "scheduler": "scheduler_state_dict" in checkpoint,
            "roc_auc": roc_auc_score(fold_labels, probs),
            **threshold_metrics(fold_labels, probs, metadata["threshold"]),
        })
        predictions[fold] = (fold_labels, probs)
    return pd.DataFrame(rows), predictions


def sweep_thresholds(labels, probabilities, thresholds, *, min_specificity=0.90):
    results = pd.DataFrame([
        threshold_metrics(labels, probabilities, threshold) for threshold in thresholds
    ])
    fpr, tpr, cutoffs = roc_curve(labels, probabilities, drop_intermediate=False)
    candidates = np.flatnonzero(np.isfinite(cutoffs) & (1 - fpr >= min_specificity))
    operating_point = pd.DataFrame()
    if candidates.size:
        best = candidates[np.argmax(tpr[candidates])]
        operating_point = pd.DataFrame([threshold_metrics(labels, probabilities, cutoffs[best])])
    return results, operating_point
