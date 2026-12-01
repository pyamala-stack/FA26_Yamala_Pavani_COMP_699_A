
"""Controlled training and validation for chest X-ray models."""

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path

import torch
from torch import nn
from torch.optim import Adam
from torch.utils.data import DataLoader

from src.config import OUTPUT_ROOT
from src.data.dataset import ChestXrayDataset
from src.models.architectures import build_model
from src.models.model_loader import get_device, save_model_checkpoint
from src.training.experiment_config import ExperimentConfig
from src.utils.logging_utils import get_experiment_logger
from src.utils.reproducibility import (
    create_generator,
    seed_worker,
    set_seed,
)


def create_data_loaders(config, device):
    """Create reproducible training and validation DataLoaders."""

    train_dataset = ChestXrayDataset(
        root=config.dataset_root,
        split="train",
        train=True,
    )

    val_dataset = ChestXrayDataset(
        root=config.dataset_root,
        split="val",
        train=False,
    )

    generator = create_generator(config.seed)

    common_settings = {
        "batch_size": config.batch_size,
        "num_workers": config.num_workers,
        "pin_memory": device.type == "cuda",
        "worker_init_fn": seed_worker,
        "persistent_workers": config.num_workers > 0,
    }

    train_loader = DataLoader(
        train_dataset,
        shuffle=True,
        generator=generator,
        **common_settings,
    )

    val_loader = DataLoader(
        val_dataset,
        shuffle=False,
        **common_settings,
    )

    return train_loader, val_loader


def run_epoch(
    model,
    data_loader,
    criterion,
    device,
    optimizer=None,
):
    """Run one training or validation epoch."""

    training = optimizer is not None

    if training:
        model.train()
    else:
        model.eval()

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    context = (
        torch.enable_grad()
        if training
        else torch.inference_mode()
    )

    with context:
        for images, labels, _ in data_loader:
            images = images.to(device)
            labels = labels.to(device)

            if training:
                optimizer.zero_grad(set_to_none=True)

            outputs = model(images)
            loss = criterion(outputs, labels)

            if training:
                loss.backward()
                optimizer.step()

            batch_size = labels.size(0)
            predictions = outputs.argmax(dim=1)

            total_loss += loss.item() * batch_size
            total_correct += (
                predictions == labels
            ).sum().item()

            total_samples += batch_size

    if total_samples == 0:
        raise RuntimeError("DataLoader returned no samples.")

    return {
        "loss": total_loss / total_samples,
        "accuracy": total_correct / total_samples,
        "samples": total_samples,
    }


def save_training_history(history, output_dir):
    """Save epoch history in JSON and CSV formats."""

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    json_path = output_dir / "training_history.json"

    with json_path.open("w", encoding="utf-8") as file:
        json.dump(history, file, indent=4)

    csv_path = output_dir / "training_history.csv"

    if history:
        with csv_path.open(
            "w",
            newline="",
            encoding="utf-8",
        ) as file:
            writer = csv.DictWriter(
                file,
                fieldnames=list(history[0].keys()),
            )
            writer.writeheader()
            writer.writerows(history)

    return json_path, csv_path


def train_model(config, output_dir=None, logger=None):
    """Train one model and save its best validation checkpoint."""

    if not isinstance(config, ExperimentConfig):
        raise TypeError(
            "config must be an ExperimentConfig instance."
        )

    set_seed(
        seed=config.seed,
        deterministic=config.deterministic,
    )

    device = get_device()

    if logger is None:
        logger = get_experiment_logger(config.model_name)

    if output_dir is None:
        run_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        output_dir = (
            Path(OUTPUT_ROOT)
            / config.model_name
            / f"run_{run_id}"
        )
    else:
        output_dir = Path(output_dir)

    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(
            f"Experiment output directory is not empty: "
            f"{output_dir.resolve()}"
        )

    output_dir.mkdir(parents=True, exist_ok=True)

    config_path = config.save(
        output_dir / "experiment_config.json"
    )

    logger.info("Starting %s experiment.", config.model_name)
    logger.info("Device: %s", device)
    logger.info("Dataset: %s", config.dataset_root)
    logger.info("Batch size: %s", config.batch_size)
    logger.info("Epochs: %s", config.epochs)
    logger.info("Learning rate: %s", config.learning_rate)
    logger.info("Random seed: %s", config.seed)
    logger.info("DataLoader workers: %s", config.num_workers)

    train_loader, val_loader = create_data_loaders(
        config,
        device,
    )

    logger.info(
        "Training samples: %s",
        len(train_loader.dataset),
    )

    logger.info(
        "Validation samples: %s",
        len(val_loader.dataset),
    )

    model = build_model(
        model_name=config.model_name,
        num_classes=config.num_classes,
        pretrained=config.pretrained,
        freeze_backbone=config.freeze_backbone,
    ).to(device)

    trainable_parameters = [
        parameter
        for parameter in model.parameters()
        if parameter.requires_grad
    ]

    if not trainable_parameters:
        raise RuntimeError(
            "No trainable model parameters were found."
        )

    criterion = nn.CrossEntropyLoss()

    optimizer = Adam(
        trainable_parameters,
        lr=config.learning_rate,
    )

    history = []
    best_val_accuracy = -1.0
    best_epoch = None

    checkpoint_path = output_dir / "best_model.pth"

    for epoch in range(1, config.epochs + 1):

        train_metrics = run_epoch(
            model=model,
            data_loader=train_loader,
            criterion=criterion,
            device=device,
            optimizer=optimizer,
        )

        val_metrics = run_epoch(
            model=model,
            data_loader=val_loader,
            criterion=criterion,
            device=device,
        )

        epoch_record = {
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "train_accuracy": train_metrics["accuracy"],
            "val_loss": val_metrics["loss"],
            "val_accuracy": val_metrics["accuracy"],
            "train_samples": train_metrics["samples"],
            "val_samples": val_metrics["samples"],
            "learning_rate": config.learning_rate,
        }

        history.append(epoch_record)

        logger.info(
            "Epoch %d/%d | "
            "Train Loss: %.4f | "
            "Train Accuracy: %.4f | "
            "Val Loss: %.4f | "
            "Val Accuracy: %.4f",
            epoch,
            config.epochs,
            train_metrics["loss"],
            train_metrics["accuracy"],
            val_metrics["loss"],
            val_metrics["accuracy"],
        )

        if val_metrics["accuracy"] > best_val_accuracy:
            best_val_accuracy = val_metrics["accuracy"]
            best_epoch = epoch

            save_model_checkpoint(
                model=model,
                checkpoint_path=checkpoint_path,
                model_name=config.model_name,
                epoch=epoch,
                optimizer=optimizer,
                best_val_accuracy=best_val_accuracy,
            )

            logger.info(
                "Best checkpoint updated at epoch %d.",
                epoch,
            )

        history_json, history_csv = save_training_history(
            history,
            output_dir,
        )

    summary = {
        "model_name": config.model_name,
        "best_epoch": best_epoch,
        "best_val_accuracy": best_val_accuracy,
        "checkpoint_path": str(checkpoint_path.resolve()),
        "experiment_config": str(config_path.resolve()),
        "training_history_json": str(history_json.resolve()),
        "training_history_csv": str(history_csv.resolve()),
        "device": str(device),
    }

    summary_path = output_dir / "experiment_summary.json"

    with summary_path.open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=4)

    logger.info(
        "%s training completed. "
        "Best validation accuracy: %.4f",
        config.model_name,
        best_val_accuracy,
    )

    print(f"\n{config.model_name} experiment completed.")
    print(f"Best epoch: {best_epoch}")
    print(
        f"Best validation accuracy: "
        f"{best_val_accuracy:.4f}"
    )
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Experiment output: {output_dir}")

    return summary


def run_experiments(
    model_names=("resnet50", "densenet121"),
    epochs=None,
    batch_size=None,
    learning_rate=None,
    pretrained=None,
    freeze_backbone=None,
    seed=None,
    num_workers=None,
):
    """Run model experiments with shared training settings."""

    if isinstance(model_names, str):
        model_names = (model_names,)

    supported_models = {
        "resnet50",
        "densenet121",
    }

    if not model_names:
        raise ValueError(
            "At least one model must be selected."
        )

    if len(set(model_names)) != len(model_names):
        raise ValueError(
            "Duplicate model names are not allowed."
        )

    invalid_models = set(model_names) - supported_models

    if invalid_models:
        raise ValueError(
            f"Unsupported models: {sorted(invalid_models)}"
        )

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    results = []

    overrides = {
        "epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "pretrained": pretrained,
        "freeze_backbone": freeze_backbone,
        "seed": seed,
        "num_workers": num_workers,
    }

    settings = {
        key: value
        for key, value in overrides.items()
        if value is not None
    }

    for model_name in model_names:

        config = ExperimentConfig(
            model_name=model_name,
            **settings,
        )

        output_dir = (
            Path(OUTPUT_ROOT)
            / model_name
            / f"run_{run_id}"
        )

        logger = get_experiment_logger(model_name)

        result = train_model(
            config=config,
            output_dir=output_dir,
            logger=logger,
        )

        results.append(result)

    print("\nEXPERIMENT SUMMARY")
    print("=" * 55)

    for result in results:
        print(
            f"{result['model_name']:15s} | "
            f"Best epoch: {result['best_epoch']} | "
            f"Validation accuracy: "
            f"{result['best_val_accuracy']:.4f}"
        )

    return results


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Train ResNet50 and DenseNet121 "
            "on the chest X-ray dataset."
        )
    )

    parser.add_argument(
        "--models",
        nargs="+",
        choices=["resnet50", "densenet121"],
        default=["resnet50", "densenet121"],
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--learning-rate",
        type=float,
        default=None,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--num-workers",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--no-pretrained",
        action="store_true",
    )

    parser.add_argument(
        "--unfreeze-backbone",
        action="store_true",
    )

    args = parser.parse_args()

    if args.epochs is not None and args.epochs <= 0:
        parser.error("--epochs must be positive.")

    if args.batch_size is not None and args.batch_size <= 0:
        parser.error("--batch-size must be positive.")

    if (
        args.learning_rate is not None
        and args.learning_rate <= 0
    ):
        parser.error("--learning-rate must be positive.")

    if args.seed is not None and args.seed < 0:
        parser.error("--seed must be non-negative.")

    if (
        args.num_workers is not None
        and args.num_workers < 0
    ):
        parser.error("--num-workers must be non-negative.")

    overrides = {
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "seed": args.seed,
        "num_workers": args.num_workers,
        "pretrained": (
            False if args.no_pretrained else None
        ),
        "freeze_backbone": (
            False if args.unfreeze_backbone else None
        ),
    }

    results = run_experiments(
        model_names=args.models,
        **overrides,
    )

    print(
        f"\nCompleted experiments: {len(results)}"
    )


if __name__ == "__main__":
    main()
