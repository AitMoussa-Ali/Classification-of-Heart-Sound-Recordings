import argparse
import os
import random
import platform
from pathlib import Path

import numpy as np
import torch
import mlflow

from torch import nn
from torch.optim import AdamW

from Models.Res1dNet31MIL import (
    Res1dNet31Encoder,
    Res1dNet31MIL,
)

from Models.TimeMIL.timemil import TimeMIL

from Training.Train_model import TrainModel

from Data_pre_processing.Build_dataset import (
    PCGDataset,
    build_data_loaders,
)

from Tracking import mlflow_config


def parse_args():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        choices=["resnet_mil", "timemil"],
        default="resnet_mil",
    )

    parser.add_argument(
        "--mode",
        choices=["smoke"],
        default="smoke",
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=1,
    )

    parser.add_argument(
        "--lr",
        type=float,
        default=1e-4,
    )

    parser.add_argument(
        "--weight-decay",
        type=float,
        default=1e-4,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/smoke"),
    )

    return parser.parse_args()


def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_smoke_dataset():

    bags = [
        torch.randn(3, 3000)
        for _ in range(8)
    ]

    labels = np.array([
        0, 1, 0, 1,
        0, 1, 0, 1,
    ])

    dataset = PCGDataset(bags, labels)

    train_idx = np.arange(6)
    valid_idx = np.arange(6, 8)

    return build_data_loaders(
        dataset,
        train_idx,
        valid_idx,
        shuffle_train=True,
    )


def build_model(model_name):

    encoder_state = Res1dNet31Encoder().state_dict()

    if model_name == "resnet_mil":

        return Res1dNet31MIL(
            encoder_state=encoder_state,
            fine_tune_last_stage=True,
        )

    if model_name == "timemil":

        return TimeMIL(
            d_model=128,
            n_head=4,
            num_block=2,
            num_classes=1,
            encoder_state=encoder_state,
            fine_tune_last_stage=True,
        )

    raise ValueError(f"Unknown model: {model_name}")


def main():

    args = parse_args()

    if args.epochs != 1:
        raise ValueError(
            "Smoke mode requires exactly 1 epoch"
        )

    set_seed(args.seed)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)
    print("Model:", args.model)
    print("Mode:", args.mode)
    print("Tracking URI:", mlflow.get_tracking_uri())

    train_loader, valid_loader = build_smoke_dataset()

    model = build_model(args.model).to(device)

    criterion = nn.BCEWithLogitsLoss()

    optimizer = AdamW(
        filter(
            lambda p: p.requires_grad,
            model.parameters()
        ),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    mlflow.set_experiment(
        "PCG_MLOps_Smoke_Training"
    )

    with mlflow.start_run(
        run_name=f"{args.model}_smoke"
    ) as run:

        # Unique identifier of the MLflow run
        run_id = run.info.run_id

        # Isolate checkpoints for each execution
        output_dir = (
            args.output_dir
            / args.model
            / run_id
        )

        output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        checkpoint_path = output_dir / "fold0.pt"

        print("MLflow Run ID:", run_id)
        print("Output directory:", output_dir)

        # Training parameters
        mlflow.log_params({
            "model": args.model,
            "mode": args.mode,
            "epochs": args.epochs,
            "learning_rate": args.lr,
            "weight_decay": args.weight_decay,
            "seed": args.seed,
            "dataset": "synthetic",
            "device": str(device),
            "train_recordings": 6,
            "valid_recordings": 2,
            "segments_per_recording": 3,
            "samples_per_segment": 3000,
        })

        # Execution environment
        mlflow.log_params({
            "python_version": platform.python_version(),
            "pytorch_version": str(torch.__version__),
            "cuda_version": torch.version.cuda or "N/A",
            "mlflow_version": mlflow.__version__,
            "operating_system": platform.system(),
            "gpu_name": (
                torch.cuda.get_device_name(0)
                if torch.cuda.is_available()
                else "N/A"
            ),
        })

        # Azure DevOps traceability
        mlflow.set_tags({
            "git_commit": os.getenv(
                "BUILD_SOURCEVERSION", "local"
            ),
            "git_branch": os.getenv(
                "BUILD_SOURCEBRANCH", "local"
            ),
            "pipeline_run_id": os.getenv(
                "BUILD_BUILDID", "local"
            ),
            "execution_environment": (
                "azure_devops"
                if os.getenv("TF_BUILD", "").lower() == "true"
                else "local"
            ),
            "training_type": "smoke_test",
        })

        trainer = TrainModel(
            model=model,
            criterion=criterion,
            optimizer=optimizer,
            train_loader=train_loader,
            device=device,
            valid_loader=valid_loader,
            start_epoch=0,
            number_epochs=args.epochs,
            checkpoint_path=str(checkpoint_path),
            patience=5,
            method=args.model,
            threeshold=0.5,
        )

        trainer.train_model(fold=0)

        # Verify checkpoint generation
        if not checkpoint_path.is_file():
            raise FileNotFoundError(
                f"Checkpoint not found: {checkpoint_path}"
            )

        # Upload checkpoints to MLflow
        mlflow.log_artifacts(
            str(output_dir),
            artifact_path="checkpoints",
        )

        print("MLflow Run ID:", run_id)
        print("Checkpoints saved to:", output_dir)
        print("Training smoke test: PASSED")


if __name__ == "__main__":
    main()