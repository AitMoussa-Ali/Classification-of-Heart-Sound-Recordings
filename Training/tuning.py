import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import optuna
import pandas as pd
import torch
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

from Training.Train_model import TrainModel
from Training.validation import SUMMARY_METRICS, threshold_metrics


THRESHOLDS = (0.4, 0.5, 0.55)


def tune_cross_validation(
    train_fold, folds, output_dir, *, n_trials, epochs, seed, lr_range, weight_decay_range,
    scheduler_patience, encoder_lr_range=None,
):
    """Save the winning fold checkpoints, trial history and cross-validation summary."""
    if n_trials < 1 or epochs < 1:
        raise ValueError("Optuna requires at least one trial and one epoch per fold.")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    study = optuna.create_study(
        direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed, n_startup_trials=5),
    )
    best_score = float("-inf")
    with TemporaryDirectory(dir=output_dir.parent, prefix=".optuna-") as work:
        work_dir = Path(work)
        winner = work_dir / "winner"
        winner.mkdir()

        def objective(trial):
            nonlocal best_score
            learning_rate = trial.suggest_float("learning_rate", *lr_range, log=True)
            weight_decay = trial.suggest_float("weight_decay", *weight_decay_range, log=True)
            encoder_params = {}
            lr_details = f"initial LR={learning_rate:.3g}"
            if encoder_lr_range is not None:
                encoder_lr = trial.suggest_float("encoder_learning_rate", *encoder_lr_range, log=True)
                encoder_params["encoder_learning_rate"] = encoder_lr
                lr_details += f" | encoder LR={encoder_lr:.3g}"
            print(f"Optuna trial {trial.number} | {lr_details} | weight decay={weight_decay:.3g}")
            scores = {threshold: [] for threshold in THRESHOLDS}
            predictions = []
            with TemporaryDirectory(dir=work_dir, prefix="trial-") as temp:
                trial_dir = Path(temp)
                for fold, (train_idx, valid_idx) in enumerate(folds):
                    results = train_fold(
                        fold, train_idx, valid_idx, learning_rate=learning_rate,
                        weight_decay=weight_decay, threshold=0.5, epochs=epochs,
                        checkpoint_dir=trial_dir, trial_number=trial.number, **encoder_params,
                    )
                    labels, probabilities = results["best_val_labels"], results["best_val_probs"]
                    predictions.append((labels, probabilities))
                    for threshold in THRESHOLDS:
                        scores[threshold].append(
                            float(balanced_accuracy_score(labels, probabilities >= threshold))
                        )

                means = {threshold: float(np.mean(values)) for threshold, values in scores.items()}
                threshold = max(THRESHOLDS, key=lambda value: (means[value], -abs(value - 0.5)))
                trial.set_user_attr("threshold", threshold)
                trial.set_user_attr("fold_balanced_accuracy", scores[threshold])
                trial.set_user_attr("threshold_scores", {str(key): value for key, value in means.items()})

                if means[threshold] > best_score:
                    metrics = pd.DataFrame([
                        {
                            **threshold_metrics(labels, probabilities, threshold),
                            "roc_auc": roc_auc_score(labels, probabilities),
                        }
                        for labels, probabilities in predictions
                    ])
                    performance = metrics[list(SUMMARY_METRICS)].agg(["mean", "std"]).to_dict()
                    trial.set_user_attr("cv_performance", performance)
                    for path in trial_dir.glob("fold*.pt"):
                        shutil.copyfile(path, winner / path.name)
                    best_score = means[threshold]
                return means[threshold]

        study.optimize(objective, n_trials=n_trials)
        best_trial = study.best_trial
        threshold = best_trial.user_attrs["threshold"]
        for path in sorted(winner.glob("fold*.pt")):
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
            checkpoint["validation"]["threshold"] = threshold
            if "best_checkpoint" in checkpoint:
                checkpoint["best_checkpoint"]["validation"]["threshold"] = threshold
            TrainModel._save_checkpoint(checkpoint, output_dir / path.name)

    study.trials_dataframe().to_csv(output_dir / "optuna_trials.csv", index=False)
    summary = {
        "trial": best_trial.number,
        "n_folds": len(folds),
        "best_params": {**best_trial.params, "threshold": threshold, "scheduler_patience": scheduler_patience},
        "performance": best_trial.user_attrs["cv_performance"],
    }
    (output_dir / "optuna_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return study
