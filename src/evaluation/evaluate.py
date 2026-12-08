
"""Evaluate trained models on the chest X-ray test dataset."""

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch

from PIL import Image
from sklearn.metrics import roc_curve, auc
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.datasets import ImageFolder

from src.config import CLASS_NAMES, NUM_CLASSES
from src.models import get_device, load_model
from src.evaluation.metrics import (
    calculate_metrics,
    print_metrics,
    save_metrics,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

TEST_DIR = PROJECT_ROOT / "data" / "lung_xray_split_clean" / "test"

EXPERIMENT_DIR = PROJECT_ROOT / "outputs" / "experiments"

EVALUATION_DIR = PROJECT_ROOT / "outputs" / "evaluation"

MODEL_NAMES = ("resnet50", "densenet121")

IMAGE_SIZE = 224

EXPECTED_TEST_SAMPLES = 523


def get_test_transform():
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])


class TestDataset(Dataset):

    def __init__(self, root, transform=None):
        self.root = Path(root).resolve()

        if not self.root.is_dir():
            raise FileNotFoundError(
                f"Test directory not found: {self.root}"
            )

        self.dataset = ImageFolder(
            root=str(self.root),
            transform=transform,
        )

        self.classes = list(CLASS_NAMES)

        self.class_to_idx = {
            name: index
            for index, name in enumerate(self.classes)
        }

        if set(self.dataset.classes) != set(self.classes):
            raise ValueError(
                f"Unexpected test classes: {self.dataset.classes}"
            )

        self.label_mapping = {
            old_index: self.class_to_idx[class_name]
            for class_name, old_index
            in self.dataset.class_to_idx.items()
        }

        self.samples = self.dataset.samples

        self.targets = [
            self.label_mapping[label]
            for _, label in self.samples
        ]

        if len(self.samples) == 0:
            raise RuntimeError("Test dataset is empty.")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        image_path, original_label = self.samples[index]

        with Image.open(image_path) as image:
            image = image.convert("RGB")

            if self.dataset.transform is not None:
                image = self.dataset.transform(image)

        label = self.label_mapping[original_label]

        relative_path = Path(image_path).relative_to(
            self.root
        ).as_posix()

        return image, label, relative_path


def create_test_loader(
    test_dir=TEST_DIR,
    batch_size=8,
    num_workers=0,
    device=None,
):
    if batch_size <= 0:
        raise ValueError("Batch size must be positive.")

    if num_workers < 0:
        raise ValueError("Number of workers cannot be negative.")

    dataset = TestDataset(
        root=test_dir,
        transform=get_test_transform(),
    )

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(
            device is not None
            and torch.device(device).type == "cuda"
        ),
        drop_last=False,
    )

    return dataset, loader


def find_latest_checkpoint(
    model_name,
    experiment_dir=EXPERIMENT_DIR,
):
    model_name = model_name.lower()

    if model_name not in MODEL_NAMES:
        raise ValueError(
            f"Unsupported model: {model_name}"
        )

    model_dir = Path(experiment_dir) / model_name

    if not model_dir.is_dir():
        raise FileNotFoundError(
            f"Experiment directory not found: {model_dir}"
        )

    checkpoints = [
        path
        for path in model_dir.glob("run_*/best_model.pth")
        if path.is_file()
        and (path.parent / "experiment_summary.json").is_file()
        and (path.parent / "experiment_config.json").is_file()
    ]

    if not checkpoints:
        raise FileNotFoundError(
            f"No completed experiment found for {model_name}"
        )

    checkpoints.sort(
        key=lambda path: path.parent.name,
        reverse=True,
    )

    return checkpoints[0]


def read_experiment_config(checkpoint_path):
    config_path = (
        Path(checkpoint_path).parent
        / "experiment_config.json"
    )

    if not config_path.is_file():
        return None

    with config_path.open("r", encoding="utf-8") as file:
        return json.load(file)


def run_inference(model, loader, device):
    model.eval()

    true_labels = []
    predicted_labels = []
    probabilities = []
    image_paths = []

    total_samples = len(loader.dataset)
    processed_samples = 0

    with torch.inference_mode():
        for batch_index, batch in enumerate(loader, start=1):
            images, labels, paths = batch

            images = images.to(
                device,
                non_blocking=True,
            )

            outputs = model(images)

            if outputs.ndim != 2:
                raise RuntimeError(
                    f"Invalid model output: {outputs.shape}"
                )

            if outputs.shape != (labels.size(0), NUM_CLASSES):
                raise RuntimeError(
                    f"Expected output shape "
                    f"({labels.size(0)}, {NUM_CLASSES}), "
                    f"received {tuple(outputs.shape)}."
                )

            if not torch.isfinite(outputs).all():
                raise RuntimeError(
                    "Model output contains non-finite values."
                )

            batch_probabilities = torch.softmax(
                outputs,
                dim=1,
            )

            predictions = batch_probabilities.argmax(dim=1)

            true_labels.extend(
                labels.cpu().numpy().tolist()
            )

            predicted_labels.extend(
                predictions.cpu().numpy().tolist()
            )

            probabilities.extend(
                batch_probabilities.cpu().numpy().tolist()
            )

            image_paths.extend(paths)

            processed_samples += labels.size(0)

            if (
                batch_index == 1
                or batch_index % 10 == 0
                or batch_index == len(loader)
            ):
                print(
                    f"Processed: {processed_samples}/"
                    f"{total_samples} images",
                    flush=True,
                )

    y_true = np.asarray(true_labels, dtype=np.int64)

    y_pred = np.asarray(predicted_labels, dtype=np.int64)

    y_prob = np.asarray(probabilities, dtype=np.float64)

    if len(y_true) != total_samples:
        raise RuntimeError(
            "Inference sample count does not match dataset size."
        )

    if len(set(image_paths)) != total_samples:
        raise RuntimeError(
            "Duplicate image paths found in predictions."
        )

    return y_true, y_pred, y_prob, image_paths


def save_predictions(
    y_true,
    y_pred,
    y_prob,
    image_paths,
    output_path,
):
    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    probability_columns = [
        "prob_" + name.lower().replace(" ", "_")
        for name in CLASS_NAMES
    ]

    fieldnames = [
        "image_path",
        "true_label",
        "true_class",
        "predicted_label",
        "predicted_class",
        "confidence",
        "correct",
        *probability_columns,
    ]

    with output_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )

        writer.writeheader()

        for index, image_path in enumerate(image_paths):
            true_label = int(y_true[index])
            predicted_label = int(y_pred[index])

            row = {
                "image_path": image_path,
                "true_label": true_label,
                "true_class": CLASS_NAMES[true_label],
                "predicted_label": predicted_label,
                "predicted_class": CLASS_NAMES[predicted_label],
                "confidence": float(
                    y_prob[index, predicted_label]
                ),
                "correct": int(
                    true_label == predicted_label
                ),
            }

            for class_index, column in enumerate(
                probability_columns
            ):
                row[column] = float(
                    y_prob[index, class_index]
                )

            writer.writerow(row)

    return output_path


def save_class_metrics(metrics, output_path):
    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fieldnames = [
        "class_name",
        "class_index",
        "precision",
        "recall",
        "sensitivity",
        "specificity",
        "f1_score",
        "support",
        "predicted_count",
        "true_positives",
        "true_negatives",
        "false_positives",
        "false_negatives",
        "roc_auc",
    ]

    with output_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )

        writer.writeheader()

        for class_name, values in metrics[
            "class_metrics"
        ].items():
            row = {
                "class_name": class_name,
                **values,
            }

            roc_results = metrics.get("roc_auc")

            row["roc_auc"] = (
                roc_results["per_class"].get(class_name)
                if roc_results is not None
                else None
            )

            writer.writerow(row)

    return output_path


def save_confusion_matrix(
    matrix,
    model_name,
    output_path,
    normalize=False,
):
    matrix = np.asarray(matrix)

    if normalize:
        row_totals = matrix.sum(
            axis=1,
            keepdims=True,
        )

        matrix = np.divide(
            matrix.astype(float),
            row_totals,
            out=np.zeros_like(matrix, dtype=float),
            where=row_totals != 0,
        )

    fig, ax = plt.subplots(figsize=(8, 6))

    image = ax.imshow(
        matrix,
        interpolation="nearest",
        cmap="Blues",
        vmin=0,
        vmax=1 if normalize else None,
    )

    fig.colorbar(image, ax=ax)

    ax.set(
        xticks=np.arange(NUM_CLASSES),
        yticks=np.arange(NUM_CLASSES),
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
        xlabel="Predicted class",
        ylabel="True class",
    )

    title = (
        "Normalized Confusion Matrix"
        if normalize
        else "Confusion Matrix"
    )

    ax.set_title(
        f"{model_name.upper()} - {title}"
    )

    plt.setp(
        ax.get_xticklabels(),
        rotation=25,
        ha="right",
    )

    threshold = matrix.max() / 2

    for row in range(NUM_CLASSES):
        for column in range(NUM_CLASSES):
            value = matrix[row, column]

            label = (
                f"{value:.2%}"
                if normalize
                else str(int(value))
            )

            ax.text(
                column,
                row,
                label,
                ha="center",
                va="center",
                color=(
                    "white"
                    if value > threshold
                    else "black"
                ),
            )

    fig.tight_layout()

    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    return Path(output_path)


def save_roc_curves(
    y_true,
    y_prob,
    model_name,
    output_path,
):
    fig, ax = plt.subplots(figsize=(8, 6))

    for index, class_name in enumerate(CLASS_NAMES):
        binary_labels = (
            y_true == index
        ).astype(int)

        if len(np.unique(binary_labels)) < 2:
            continue

        fpr, tpr, _ = roc_curve(
            binary_labels,
            y_prob[:, index],
        )

        class_auc = auc(fpr, tpr)

        ax.plot(
            fpr,
            tpr,
            linewidth=2,
            label=(
                f"{class_name} "
                f"(AUC = {class_auc:.4f})"
            ),
        )

    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        color="gray",
        label="Random classifier",
    )

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.05)

    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")

    ax.set_title(
        f"{model_name.upper()} - ROC Curves"
    )

    ax.legend(loc="lower right")
    ax.grid(alpha=0.25)

    fig.tight_layout()

    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    return Path(output_path)


def save_evaluation_summary(
    model_name,
    checkpoint_path,
    test_dir,
    metrics,
    output_dir,
    device,
    experiment_config=None,
):
    roc_results = metrics.get("roc_auc") or {}

    summary = {
        "model_name": model_name,
        "evaluation_date": datetime.now().isoformat(),
        "checkpoint_path": str(
            Path(checkpoint_path).resolve()
        ),
        "test_directory": str(
            Path(test_dir).resolve()
        ),
        "output_directory": str(
            Path(output_dir).resolve()
        ),
        "device": str(device),
        "class_names": list(CLASS_NAMES),
        "total_samples": metrics["total_samples"],
        "correct_predictions": metrics[
            "correct_predictions"
        ],
        "incorrect_predictions": metrics[
            "incorrect_predictions"
        ],
        "accuracy": metrics["accuracy"],
        "balanced_accuracy": metrics[
            "balanced_accuracy"
        ],
        "macro_precision": metrics["macro_precision"],
        "macro_recall": metrics["macro_recall"],
        "macro_f1": metrics["macro_f1"],
        "weighted_precision": metrics[
            "weighted_precision"
        ],
        "weighted_recall": metrics["weighted_recall"],
        "weighted_f1": metrics["weighted_f1"],
        "macro_roc_auc": roc_results.get("macro_ovr"),
        "weighted_roc_auc": roc_results.get(
            "weighted_ovr"
        ),
        "experiment_config": experiment_config,
        "warnings": metrics["warnings"],
    }

    summary_path = (
        Path(output_dir)
        / "evaluation_summary.json"
    )

    with summary_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            summary,
            file,
            indent=4,
            allow_nan=False,
        )

    return summary


def evaluate_model(
    model_name,
    checkpoint_path=None,
    test_dir=TEST_DIR,
    output_dir=None,
    batch_size=8,
    num_workers=0,
    device=None,
    expected_samples=EXPECTED_TEST_SAMPLES,
):
    model_name = model_name.lower()

    if model_name not in MODEL_NAMES:
        raise ValueError(
            f"Unsupported model: {model_name}"
        )

    if len(CLASS_NAMES) != NUM_CLASSES:
        raise ValueError(
            "Class names and number of classes do not match."
        )

    if device is None:
        device = get_device()

    device = torch.device(device)

    if checkpoint_path is None:
        checkpoint_path = find_latest_checkpoint(
            model_name
        )

    checkpoint_path = Path(
        checkpoint_path
    ).resolve()

    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    experiment_config = read_experiment_config(
        checkpoint_path
    )

    if experiment_config is not None:
        configured_model = experiment_config.get(
            "model_name"
        )

        if (
            configured_model is not None
            and configured_model.lower() != model_name
        ):
            raise ValueError(
                "Checkpoint experiment model does not match "
                "the requested architecture."
            )

        configured_classes = experiment_config.get(
            "class_names"
        )

        if (
            configured_classes is not None
            and list(configured_classes) != list(CLASS_NAMES)
        ):
            raise ValueError(
                "Checkpoint class order does not match CLASS_NAMES."
            )

    dataset, loader = create_test_loader(
        test_dir=test_dir,
        batch_size=batch_size,
        num_workers=num_workers,
        device=device,
    )

    if (
        expected_samples is not None
        and len(dataset) != expected_samples
    ):
        raise RuntimeError(
            f"Expected {expected_samples} test images, "
            f"found {len(dataset)}."
        )

    if set(dataset.targets) != set(range(NUM_CLASSES)):
        raise RuntimeError(
            "One or more classes are missing from the test set."
        )

    if output_dir is None:
        run_id = datetime.now().strftime(
            "run_%Y%m%d_%H%M%S_%f"
        )

        output_dir = (
            EVALUATION_DIR
            / model_name
            / run_id
        )

    output_dir = Path(output_dir).resolve()

    test_root = Path(test_dir).resolve()

    if (
        output_dir == test_root
        or test_root in output_dir.parents
    ):
        raise ValueError(
            "Evaluation output cannot be inside the test dataset."
        )

    if output_dir.exists():
        if not output_dir.is_dir():
            raise FileExistsError(
                f"Invalid output directory: {output_dir}"
            )

        if any(output_dir.iterdir()):
            raise FileExistsError(
                f"Evaluation directory is not empty: "
                f"{output_dir}"
            )

    print("\n" + "=" * 70)
    print(f"EVALUATING {model_name.upper()}")
    print("=" * 70)

    print("Device:", device)
    print("Checkpoint:", checkpoint_path)
    print("Test directory:", test_root)
    print("Test samples:", len(dataset))
    print("Batch size:", batch_size)
    print("DataLoader workers:", num_workers)
    print("Class mapping:", dataset.class_to_idx)

    print("\nTEST CLASS DISTRIBUTION")

    for index, class_name in enumerate(CLASS_NAMES):
        count = dataset.targets.count(index)

        print(f"{class_name:18s}: {count}")

    model = load_model(
        model_name,
        checkpoint_path,
        device=device,
    )

    model.eval()

    print("\nCheckpoint loaded successfully.")
    print("Starting test inference...\n")

    y_true, y_pred, y_prob, image_paths = run_inference(
        model,
        loader,
        device,
    )

    metrics = calculate_metrics(
        y_true,
        y_pred,
        y_prob,
    )

    print_metrics(
        metrics,
        model_name=model_name,
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    save_metrics(
        metrics,
        output_dir / "metrics.json",
    )

    save_predictions(
        y_true,
        y_pred,
        y_prob,
        image_paths,
        output_dir / "predictions.csv",
    )

    save_class_metrics(
        metrics,
        output_dir / "class_metrics.csv",
    )

    np.save(
        output_dir / "confusion_matrix.npy",
        np.asarray(
            metrics["confusion_matrix"],
            dtype=np.int64,
        ),
    )

    save_confusion_matrix(
        metrics["confusion_matrix"],
        model_name,
        output_dir / "confusion_matrix.png",
    )

    save_confusion_matrix(
        metrics["confusion_matrix"],
        model_name,
        output_dir / "confusion_matrix_normalized.png",
        normalize=True,
    )

    save_roc_curves(
        y_true,
        y_prob,
        model_name,
        output_dir / "roc_curves.png",
    )

    summary = save_evaluation_summary(
        model_name=model_name,
        checkpoint_path=checkpoint_path,
        test_dir=test_dir,
        metrics=metrics,
        output_dir=output_dir,
        device=device,
        experiment_config=experiment_config,
    )

    print("\nSAVED EVALUATION FILES")
    print("-" * 70)

    for path in sorted(output_dir.iterdir()):
        if path.is_file():
            print(path.name)

    print("\nEvaluation completed successfully.")
    print("Output directory:", output_dir)

    del model

    if device.type == "cuda":
        torch.cuda.empty_cache()

    return summary


def evaluate_all_models(
    model_names=MODEL_NAMES,
    test_dir=TEST_DIR,
    batch_size=8,
    num_workers=0,
    expected_samples=EXPECTED_TEST_SAMPLES,
    checkpoint_paths=None,
):
    model_names = tuple(model_names)

    if not model_names:
        raise ValueError("No models selected.")

    if len(set(model_names)) != len(model_names):
        raise ValueError("Duplicate models selected.")

    device = get_device()

    run_id = datetime.now().strftime(
        "run_%Y%m%d_%H%M%S_%f"
    )

    checkpoint_paths = checkpoint_paths or {}

    summaries = {}

    for model_name in model_names:
        output_dir = (
            EVALUATION_DIR
            / model_name
            / run_id
        )

        summaries[model_name] = evaluate_model(
            model_name=model_name,
            checkpoint_path=checkpoint_paths.get(
                model_name
            ),
            test_dir=test_dir,
            output_dir=output_dir,
            batch_size=batch_size,
            num_workers=num_workers,
            device=device,
            expected_samples=expected_samples,
        )

    print("\n" + "=" * 70)
    print("TEST EVALUATION RESULTS")
    print("=" * 70)

    print(
        f"{'Model':18s}"
        f"{'Accuracy':>12s}"
        f"{'Macro F1':>12s}"
        f"{'ROC-AUC':>12s}"
    )

    for model_name, summary in summaries.items():
        roc_auc = summary["macro_roc_auc"]

        auc_text = (
            f"{roc_auc:.4f}"
            if roc_auc is not None
            else "N/A"
        )

        print(
            f"{model_name:18s}"
            f"{summary['accuracy']:>12.4f}"
            f"{summary['macro_f1']:>12.4f}"
            f"{auc_text:>12s}"
        )

    print("\nALL MODEL EVALUATIONS COMPLETED")

    return summaries


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate trained ResNet50 and DenseNet121 "
            "models on the chest X-ray test dataset."
        )
    )

    parser.add_argument(
        "--models",
        nargs="+",
        choices=MODEL_NAMES,
        default=list(MODEL_NAMES),
    )

    parser.add_argument(
        "--test-dir",
        type=Path,
        default=TEST_DIR,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
    )

    parser.add_argument(
        "--num-workers",
        type=int,
        default=0,
    )

    parser.add_argument(
        "--expected-samples",
        type=int,
        default=EXPECTED_TEST_SAMPLES,
    )

    parser.add_argument(
        "--resnet50-checkpoint",
        type=Path,
        default=None,
    )

    parser.add_argument(
        "--densenet121-checkpoint",
        type=Path,
        default=None,
    )

    args = parser.parse_args()

    checkpoint_paths = {
        "resnet50": args.resnet50_checkpoint,
        "densenet121": args.densenet121_checkpoint,
    }

    evaluate_all_models(
        model_names=args.models,
        test_dir=args.test_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        expected_samples=args.expected_samples,
        checkpoint_paths=checkpoint_paths,
    )


if __name__ == "__main__":
    main()
