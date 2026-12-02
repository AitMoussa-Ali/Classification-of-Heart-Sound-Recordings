"""Compare MIL pooling on development recordings with a fixed training budget."""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Subset

from Data_pre_processing.Build_dataset import PCGDataset
from Data_pre_processing.Data_pipeline import build_recording_bags, recording_subject_groups
from Data_pre_processing.Signal_treatement import split_signals_and_build
from Data_pre_processing.data_cleaning import data_cleaning, training_folders_names
from Models.TimeMIL.feature_extractor import FeatureExtractor


class PoolingMIL(nn.Module):
    def __init__(self, pooling):
        super().__init__()
        self.encoder = FeatureExtractor()
        self.classifier = nn.Sequential(nn.Linear(128, 256), nn.ReLU(), nn.Linear(256, 1))
        self.attention = None
        if pooling == "gated":
            self.value = nn.Linear(128, 64)
            self.gate = nn.Linear(128, 64)
            self.attention = nn.Linear(64, 1)

    def forward(self, windows, lengths, mask):
        embeddings = self.encoder(windows.unsqueeze(0)).squeeze(0)
        embeddings = pad_sequence(embeddings.split(lengths), batch_first=True)
        if self.attention is None:
            weights = mask / mask.sum(dim=1, keepdim=True)
        else:
            gated = self.value(embeddings).tanh() * self.gate(embeddings).sigmoid()
            scores = self.attention(gated).squeeze(-1)
            weights = scores.masked_fill(~mask, -torch.inf).softmax(dim=1)
        pooled = (embeddings * weights.unsqueeze(-1)).sum(dim=1)
        return self.classifier(pooled).squeeze(-1)


def collate_recordings(batch):
    bags, labels = zip(*batch)
    lengths = [len(bag) for bag in bags]
    mask = torch.arange(max(lengths)) < torch.tensor(lengths).unsqueeze(1)
    return torch.cat(bags), lengths, mask, torch.stack(labels)


def development_data(duration, overlap, tail_rule):
    folders = [folder for folder in training_folders_names if folder != "training-e"]
    _, records = data_cleaning(training_folders=folders)
    records = records.reset_index(drop=True)
    segments = split_signals_and_build(records, segment_duration=duration, overlap=overlap, tail_rule=tail_rule)
    bags, labels = build_recording_bags(records, segments)
    subject_groups, group_sources = recording_subject_groups(records)
    groups = segments.groupby(["folder name", "file"], sort=False)

    metadata = []
    for folder, name in records[["folder name", "file"]].itertuples(index=False, name=None):
        group = groups.get_group((folder, name))
        valid_samples = group["valid_samples"]
        frames = (group["start_sample"] + valid_samples).max()
        metadata.append({
            "folder": folder, "recording_id": name,
            "duration_seconds": frames / 2000, "windows": len(group),
            "padding_fraction": float(1 - valid_samples.mean() / (duration * 2000)),
        })
    metadata = pd.DataFrame(metadata).assign(label=labels, group_source=group_sources)
    return PCGDataset(bags, labels), metadata, subject_groups


def run_fold(dataset, train, valid, pooling, args, device, seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model = PoolingMIL(pooling).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-2)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(1.23, device=device))
    train_loader = DataLoader(
        Subset(dataset, train.tolist()), batch_size=args.batch_size, shuffle=True,
        generator=torch.Generator().manual_seed(seed), collate_fn=collate_recordings,
    )
    valid_loader = DataLoader(
        Subset(dataset, valid.tolist()), batch_size=args.batch_size, collate_fn=collate_recordings,
    )
    for epoch in range(args.epochs):
        model.train()
        total_loss = torch.zeros((), device=device)
        for windows, lengths, mask, labels in train_loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(windows.to(device), lengths, mask.to(device))
            loss = criterion(logits, labels.to(device))
            loss.backward()
            optimizer.step()
            total_loss += loss.detach() * len(labels)
        print(f"Seed {seed} {pooling} epoch {epoch + 1}/{args.epochs} loss {total_loss.item() / len(train):.4f}", flush=True)

    model.eval()
    with torch.inference_mode():
        return np.concatenate([
            model(windows.to(device), lengths, mask.to(device)).sigmoid().cpu().numpy()
            for windows, lengths, mask, _ in valid_loader
        ])


def metrics(frame):
    labels = frame["label"].to_numpy()
    scores = frame["probability"].to_numpy()
    tn, fp, fn, tp = confusion_matrix(labels, scores >= 0.5, labels=[0, 1]).ravel()
    constrained = []
    for threshold in np.unique(scores):
        predicted = scores >= threshold
        recall = predicted[labels == 1].mean()
        if recall > 0.85:
            constrained.append(((predicted == labels).mean(), recall, threshold))
    accuracy, recall, threshold = max(constrained)
    return {
        "recordings": len(labels), "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "accuracy_at_0_5": (tn + tp) / len(labels),
        "abnormal_recall_at_0_5": tp / (tp + fn),
        "normal_recall_at_0_5": tn / (tn + fp),
        "average_precision": average_precision_score(labels, scores),
        "roc_auc": roc_auc_score(labels, scores),
        "best_accuracy_above_85_recall": accuracy,
        "recall_at_diagnostic_threshold": recall,
        "diagnostic_threshold": threshold,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--segment-duration", type=int, default=3)
    parser.add_argument("--overlap", type=float, default=1.5)
    parser.add_argument("--tail-rule", choices=("end_aligned", "legacy"), default="end_aligned")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.segment_duration) < 1:
        parser.error("Epochs, batch size and segment duration must be positive.")
    if not 0 <= args.overlap < args.segment_duration:
        parser.error("Overlap must be nonnegative and shorter than a segment.")

    args.output.mkdir(parents=True, exist_ok=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = vars(args) | {
        "device": str(device), "folds": 3, "splitter": "StratifiedGroupKFold",
        "split_seed": 42, "first_training_seed": 100,
        "optimizer": "AdamW", "learning_rate": 3e-4, "weight_decay": 1e-2, "pos_weight": 1.23,
    }
    (args.output / "config.json").write_text(json.dumps(config, default=str, indent=2), encoding="utf-8")
    print(f"Building development bags on {device}", flush=True)
    dataset, metadata, subject_groups = development_data(args.segment_duration, args.overlap, args.tail_rule)
    splitter = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)
    results = []
    for fold, (train, valid) in enumerate(splitter.split(metadata, metadata["label"], subject_groups)):
        for pooling in ("mean", "gated"):
            probabilities = run_fold(dataset, train, valid, pooling, args, device, seed=100 + fold)
            frame = metadata.iloc[valid].assign(fold=fold, pooling=pooling, probability=probabilities)
            results.append(frame)
            pd.concat(results, ignore_index=True).to_csv(args.output / "oof_predictions.csv", index=False)
    predictions = pd.concat(results, ignore_index=True)
    if len(predictions) != 2 * len(metadata) or predictions.duplicated(["pooling", "folder", "recording_id"]).any():
        raise ValueError("Expected one out-of-fold prediction per model and recording.")

    rows = []
    for pooling, frame in predictions.groupby("pooling"):
        rows.append({"pooling": pooling, "group": "overall", **metrics(frame)})
        for column in ("fold", "folder"):
            for group, subset in frame.groupby(column):
                rows.append({"pooling": pooling, "group": f"{column}={group}", **metrics(subset)})
    summary = pd.DataFrame(rows)
    summary.to_csv(args.output / "metrics.csv", index=False)
    print(summary[summary["group"] == "overall"].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
