
"""Compare Grad-CAM explanations across trained models."""

import argparse
import json
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from PIL import Image

from src.config import CLASS_NAMES

from src.models import get_device, load_model

from src.explainability.gradcam import (
    GradCAM,
    get_target_layer,
    load_input_image,
    create_heatmap_overlay,
)

from src.evaluation.error_analysis import (
    ERROR_ANALYSIS_ROOT,
    COMPARISON_GROUPS,
)


ROOT = Path(__file__).resolve().parents[2]

EXPLANATION_ROOT = (
    ROOT / "outputs" / "explainability"
)

MODEL_NAMES = (
    "resnet50",
    "densenet121",
)

HEATMAP_THRESHOLD = 0.50

OVERLAY_ALPHA = 0.40


def find_latest_error_analysis(
    error_root=ERROR_ANALYSIS_ROOT,
):
    error_root = Path(error_root)

    if not error_root.is_dir():
        raise FileNotFoundError(error_root)

    runs = [
        path
        for path in error_root.glob("run_*")
        if path.is_dir()
        and (path / "gradcam_candidates.csv").is_file()
        and (path / "error_analysis_summary.json").is_file()
    ]

    if not runs:
        raise FileNotFoundError(
            "No completed error analysis run found."
        )

    return sorted(
        runs,
        key=lambda path: path.name,
    )[-1]


def read_json(path):
    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(path)

    with path.open(
        "r",
        encoding="utf-8",
    ) as file:
        return json.load(file)


def write_json(data, path):
    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            data,
            file,
            indent=4,
            allow_nan=False,
        )

    return path


def resolve_experiment_sources(error_dir):
    error_dir = Path(error_dir).resolve()

    error_summary = read_json(
        error_dir / "error_analysis_summary.json"
    )

    comparison_dir = Path(
        error_summary["comparison_directory"]
    )

    comparison_summary = read_json(
        comparison_dir / "comparison_summary.json"
    )

    checkpoint_paths = {}

    evaluation_directories = {}

    for model_name in MODEL_NAMES:
        prediction_file = Path(
            comparison_summary[
                "prediction_files"
            ][model_name]
        )

        evaluation_dir = prediction_file.parent

        evaluation_summary = read_json(
            evaluation_dir
            / "evaluation_summary.json"
        )

        if evaluation_summary["model_name"] != model_name:
            raise ValueError(
                "Evaluation model name mismatch."
            )

        checkpoint_path = Path(
            evaluation_summary["checkpoint_path"]
        ).resolve()

        if not checkpoint_path.is_file():
            raise FileNotFoundError(
                checkpoint_path
            )

        evaluation_test_root = Path(
            evaluation_summary["test_directory"]
        ).resolve()

        expected_test_root = Path(
            error_summary["test_directory"]
        ).resolve()

        if evaluation_test_root != expected_test_root:
            raise ValueError(
                "Evaluation test directory mismatch."
            )

        if list(
            evaluation_summary["class_names"]
        ) != list(CLASS_NAMES):
            raise ValueError(
                "Evaluation class mapping mismatch."
            )

        checkpoint_paths[model_name] = checkpoint_path

        evaluation_directories[model_name] = (
            evaluation_dir
        )

    return {
        "error_directory": error_dir,
        "comparison_directory": comparison_dir,
        "test_directory": Path(
            error_summary["test_directory"]
        ).resolve(),
        "checkpoint_paths": checkpoint_paths,
        "evaluation_directories": evaluation_directories,
        "evaluation_run":
            comparison_summary["evaluation_run"],
    }


def load_candidates(error_dir):
    candidate_path = (
        Path(error_dir)
        / "gradcam_candidates.csv"
    )

    frame = pd.read_csv(
        candidate_path,
        dtype={
            "candidate_id": str,
            "image_path": str,
        },
    )

    required_columns = {
        "candidate_id",
        "image_path",
        "true_label",
        "true_class",
        "comparison_group",
        "common_target_label",
        "resnet50_predicted_label",
        "resnet50_confidence",
        "densenet121_predicted_label",
        "densenet121_confidence",
    }

    missing = required_columns - set(
        frame.columns
    )

    if missing:
        raise ValueError(
            f"Missing candidate columns: {sorted(missing)}"
        )

    if frame.empty:
        raise ValueError(
            "Grad-CAM candidate file is empty."
        )

    if frame[
        list(required_columns)
    ].isna().any().any():
        raise ValueError(
            "Missing Grad-CAM candidate values."
        )

    if frame["candidate_id"].duplicated().any():
        raise ValueError(
            "Duplicate candidate identifiers."
        )

    if frame["image_path"].duplicated().any():
        raise ValueError(
            "Duplicate candidate image paths."
        )

    if not frame["candidate_id"].str.fullmatch(
        r"CAM_\d+"
    ).all():
        raise ValueError(
            "Invalid candidate identifier."
        )

    valid_labels = set(
        range(len(CLASS_NAMES))
    )

    label_columns = [
        "true_label",
        "common_target_label",
        "resnet50_predicted_label",
        "densenet121_predicted_label",
    ]

    for column in label_columns:
        if not set(frame[column]).issubset(
            valid_labels
        ):
            raise ValueError(
                f"Invalid labels in {column}."
            )

        frame[column] = frame[column].astype(int)

    expected_classes = frame["true_label"].map(
        dict(enumerate(CLASS_NAMES))
    )

    if not frame["true_class"].equals(
        expected_classes
    ):
        raise ValueError(
            "Candidate class mapping mismatch."
        )

    if not np.array_equal(
        frame["true_label"],
        frame["common_target_label"],
    ):
        raise ValueError(
            "Common target must match the true class."
        )

    r_correct = (
        frame["resnet50_predicted_label"]
        == frame["true_label"]
    )

    d_correct = (
        frame["densenet121_predicted_label"]
        == frame["true_label"]
    )

    expected_groups = np.select(
        [
            r_correct & d_correct,
            r_correct & ~d_correct,
            ~r_correct & d_correct,
            ~r_correct & ~d_correct,
        ],
        COMPARISON_GROUPS,
        default="unknown",
    )

    if not np.array_equal(
        expected_groups,
        frame["comparison_group"],
    ):
        raise ValueError(
            "Candidate comparison group mismatch."
        )

    for model_name in MODEL_NAMES:
        confidence = frame[
            f"{model_name}_confidence"
        ].to_numpy(dtype=float)

        if (
            not np.isfinite(confidence).all()
            or np.any(confidence < 0)
            or np.any(confidence > 1)
        ):
            raise ValueError(
                "Invalid candidate confidence."
            )

    return frame.sort_values(
        "candidate_id"
    ).reset_index(drop=True)


def resolve_image_path(
    test_directory,
    relative_path,
):
    test_directory = Path(
        test_directory
    ).resolve()

    relative_path = Path(relative_path)

    if relative_path.is_absolute():
        raise ValueError(
            "Candidate image path must be relative."
        )

    image_path = (
        test_directory / relative_path
    ).resolve()

    if test_directory not in image_path.parents:
        raise ValueError(
            "Candidate image is outside the test directory."
        )

    if not image_path.is_file():
        raise FileNotFoundError(image_path)

    return image_path


def validate_heatmaps(first, second):
    first = np.asarray(
        first,
        dtype=np.float64,
    )

    second = np.asarray(
        second,
        dtype=np.float64,
    )

    if first.ndim != 2 or second.ndim != 2:
        raise ValueError(
            "Heatmaps must be two-dimensional."
        )

    if first.shape != second.shape:
        raise ValueError(
            "Heatmap dimensions do not match."
        )

    if first.size == 0:
        raise ValueError(
            "Heatmaps cannot be empty."
        )

    for heatmap in (first, second):
        if not np.isfinite(heatmap).all():
            raise ValueError(
                "Non-finite heatmap values detected."
            )

        if (
            np.any(heatmap < 0)
            or np.any(heatmap > 1)
        ):
            raise ValueError(
                "Heatmap values must be between zero and one."
            )

    return first, second


def calculate_pearson_correlation(first, second):
    first, second = validate_heatmaps(
        first,
        second,
    )

    first = first.ravel()
    second = second.ravel()

    if (
        first.std() <= 1e-12
        or second.std() <= 1e-12
    ):
        return None

    correlation = np.corrcoef(
        first,
        second,
    )[0, 1]

    return float(
        np.clip(correlation, -1, 1)
    )


def calculate_cosine_similarity(first, second):
    first, second = validate_heatmaps(
        first,
        second,
    )

    first = first.ravel()
    second = second.ravel()

    denominator = (
        np.linalg.norm(first)
        * np.linalg.norm(second)
    )

    if denominator <= 1e-12:
        return None

    similarity = (
        np.dot(first, second)
        / denominator
    )

    return float(
        np.clip(similarity, 0, 1)
    )


def calculate_spatial_overlap(
    first,
    second,
    threshold=HEATMAP_THRESHOLD,
):
    if not 0 < threshold <= 1:
        raise ValueError(
            "Threshold must be in the interval (0, 1]."
        )

    first, second = validate_heatmaps(
        first,
        second,
    )

    first_mask = first >= threshold
    second_mask = second >= threshold

    intersection = int(
        np.logical_and(
            first_mask,
            second_mask,
        ).sum()
    )

    union = int(
        np.logical_or(
            first_mask,
            second_mask,
        ).sum()
    )

    first_area = int(first_mask.sum())
    second_area = int(second_mask.sum())

    combined_area = first_area + second_area

    return {
        "iou": (
            intersection / union
            if union > 0
            else None
        ),
        "dice": (
            2 * intersection / combined_area
            if combined_area > 0
            else None
        ),
        "resnet50_activation_coverage":
            first_area / first.size,
        "densenet121_activation_coverage":
            second_area / second.size,
    }


def calculate_activation_center(heatmap):
    heatmap = np.asarray(
        heatmap,
        dtype=np.float64,
    )

    total_activation = float(
        heatmap.sum()
    )

    if total_activation <= 1e-12:
        return None

    rows, columns = np.indices(
        heatmap.shape
    )

    center_x = float(
        (columns * heatmap).sum()
        / total_activation
    )

    center_y = float(
        (rows * heatmap).sum()
        / total_activation
    )

    return center_x, center_y


def calculate_center_distance(first, second):
    first, second = validate_heatmaps(
        first,
        second,
    )

    first_center = calculate_activation_center(
        first
    )

    second_center = calculate_activation_center(
        second
    )

    if (
        first_center is None
        or second_center is None
    ):
        return None

    distance = np.linalg.norm(
        np.asarray(first_center)
        - np.asarray(second_center)
    )

    height, width = first.shape

    diagonal = np.hypot(
        height - 1,
        width - 1,
    )

    if diagonal == 0:
        return None

    return float(distance / diagonal)


def compare_heatmaps(
    first,
    second,
    threshold=HEATMAP_THRESHOLD,
    first_degenerate=False,
    second_degenerate=False,
):
    first, second = validate_heatmaps(
        first,
        second,
    )

    degenerate = (
        first_degenerate
        or second_degenerate
        or first.std() <= 1e-12
        or second.std() <= 1e-12
    )

    overlap = calculate_spatial_overlap(
        first,
        second,
        threshold=threshold,
    )

    if degenerate:
        return {
            "valid_comparison": False,
            "pearson_correlation": None,
            "cosine_similarity": None,
            "iou": None,
            "dice": None,
            "mean_absolute_difference": None,
            "normalized_center_distance": None,
            "resnet50_activation_coverage":
                overlap["resnet50_activation_coverage"],
            "densenet121_activation_coverage":
                overlap["densenet121_activation_coverage"],
        }

    return {
        "valid_comparison": True,
        "pearson_correlation":
            calculate_pearson_correlation(
                first,
                second,
            ),
        "cosine_similarity":
            calculate_cosine_similarity(
                first,
                second,
            ),
        "iou": overlap["iou"],
        "dice": overlap["dice"],
        "mean_absolute_difference": float(
            np.abs(first - second).mean()
        ),
        "normalized_center_distance":
            calculate_center_distance(
                first,
                second,
            ),
        "resnet50_activation_coverage":
            overlap["resnet50_activation_coverage"],
        "densenet121_activation_coverage":
            overlap["densenet121_activation_coverage"],
    }


def verify_model_prediction(
    result,
    expected_label,
    expected_confidence,
    tolerance=1e-4,
):
    if result["predicted_class"] != int(
        expected_label
    ):
        raise RuntimeError(
            "Grad-CAM prediction differs from "
            "the saved evaluation prediction."
        )

    if not np.isclose(
        result["confidence"],
        float(expected_confidence),
        atol=tolerance,
        rtol=0,
    ):
        raise RuntimeError(
            "Grad-CAM confidence differs from "
            "the saved evaluation confidence."
        )


def save_model_explanation(
    original_image,
    result,
    output_dir,
    prefix,
    alpha=OVERLAY_ALPHA,
):
    output_dir = Path(output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    heatmap = result["heatmap"]

    np.save(
        output_dir / f"{prefix}_heatmap.npy",
        heatmap,
    )

    plt.imsave(
        output_dir / f"{prefix}_heatmap.png",
        heatmap,
        cmap="jet",
        vmin=0,
        vmax=1,
    )

    overlay = create_heatmap_overlay(
        original_image,
        heatmap,
        alpha=alpha,
    )

    Image.fromarray(overlay).save(
        output_dir / f"{prefix}_overlay.png"
    )

    metadata = {
        key: value
        for key, value in result.items()
        if key != "heatmap"
    }

    write_json(
        metadata,
        output_dir / f"{prefix}_metadata.json",
    )


def save_paired_visualization(
    original_image,
    resnet_result,
    densenet_result,
    candidate,
    output_path,
    explanation_type,
    alpha=OVERLAY_ALPHA,
):
    fig, axes = plt.subplots(
        2,
        3,
        figsize=(12, 8),
    )

    results = [
        ("ResNet50", resnet_result),
        ("DenseNet121", densenet_result),
    ]

    for row, (model_name, result) in enumerate(
        results
    ):
        heatmap = result["heatmap"]

        overlay = create_heatmap_overlay(
            original_image,
            heatmap,
            alpha=alpha,
        )

        axes[row, 0].imshow(
            original_image
        )

        axes[row, 0].set_title(
            f"{model_name}: Original"
        )

        axes[row, 1].imshow(
            heatmap,
            cmap="jet",
            vmin=0,
            vmax=1,
        )

        target_title = (
            f"Target: {result['target_class_name']}"
        )

        if result["is_degenerate"]:
            target_title += "\nDegenerate heatmap"

        axes[row, 1].set_title(
            target_title,
            fontsize=10,
        )

        axes[row, 2].imshow(overlay)

        axes[row, 2].set_title(
            f"Prediction: "
            f"{result['predicted_class_name']}\n"
            f"Confidence: "
            f"{result['confidence']:.2%}",
            fontsize=10,
        )

        for ax in axes[row]:
            ax.axis("off")

    fig.suptitle(
        f"{candidate['candidate_id']} | "
        f"True class: {candidate['true_class']}\n"
        f"{explanation_type.replace('_', ' ').title()} | "
        f"{candidate['comparison_group']}",
        fontsize=12,
    )

    fig.tight_layout(
        rect=[0, 0, 1, 0.92]
    )

    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)


SIMILARITY_METRICS = [
    "pearson_correlation",
    "cosine_similarity",
    "iou",
    "dice",
    "mean_absolute_difference",
    "normalized_center_distance",
    "resnet50_activation_coverage",
    "densenet121_activation_coverage",
]


def summarize_similarity(frame):
    summary = {}

    for metric in SIMILARITY_METRICS:
        values = pd.to_numeric(
            frame[metric],
            errors="coerce",
        ).dropna()

        summary[metric] = {
            "valid_count": int(len(values)),
            "mean": (
                float(values.mean())
                if len(values)
                else None
            ),
            "median": (
                float(values.median())
                if len(values)
                else None
            ),
            "standard_deviation": (
                float(values.std(ddof=1))
                if len(values) > 1
                else None
            ),
            "minimum": (
                float(values.min())
                if len(values)
                else None
            ),
            "maximum": (
                float(values.max())
                if len(values)
                else None
            ),
        }

    return summary


def create_group_summary(frame, group_column):
    records = []

    for group, subset in frame.groupby(
        group_column,
        sort=True,
    ):
        valid = subset[
            subset["valid_comparison"]
        ]

        record = {
            group_column: group,
            "total_images": len(subset),
            "valid_comparisons": len(valid),
            "invalid_comparisons":
                len(subset) - len(valid),
        }

        for metric in SIMILARITY_METRICS:
            values = valid[metric].dropna()

            record[f"{metric}_mean"] = (
                float(values.mean())
                if len(values)
                else None
            )

            record[f"{metric}_median"] = (
                float(values.median())
                if len(values)
                else None
            )

        records.append(record)

    return pd.DataFrame(records)


def save_similarity_chart(frame, output_path):
    metrics = [
        "pearson_correlation",
        "cosine_similarity",
        "iou",
        "dice",
    ]

    labels = [
        "Pearson",
        "Cosine",
        "IoU",
        "Dice",
    ]

    valid = frame[
        frame["valid_comparison"]
    ]

    values = []
    valid_labels = []

    for metric, label in zip(
        metrics,
        labels,
    ):
        series = valid[metric].dropna()

        if not series.empty:
            values.append(
                series.to_numpy()
            )

            valid_labels.append(label)

    fig, ax = plt.subplots(
        figsize=(9, 5)
    )

    if values:
        ax.boxplot(
            values,
            showmeans=True,
        )

        ax.set_xticks(
            np.arange(
                1,
                len(valid_labels) + 1,
            )
        )

        ax.set_xticklabels(
            valid_labels
        )

    else:
        ax.text(
            0.5,
            0.5,
            "No valid heatmap comparisons",
            transform=ax.transAxes,
            ha="center",
            va="center",
        )

    ax.set_ylim(-1.05, 1.05)
    ax.set_ylabel("Similarity score")

    ax.set_title(
        "Common-target Grad-CAM Similarity"
    )

    ax.grid(
        axis="y",
        alpha=0.25,
    )

    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def save_group_similarity_chart(
    frame,
    output_path,
):
    valid = frame[
        frame["valid_comparison"]
    ]

    fig, ax = plt.subplots(
        figsize=(10, 5)
    )

    metrics = [
        "cosine_similarity",
        "iou",
        "dice",
    ]

    width = 0.25

    x = np.arange(
        len(COMPARISON_GROUPS)
    )

    for index, metric in enumerate(metrics):
        means = []

        for group in COMPARISON_GROUPS:
            subset = valid[
                valid["comparison_group"] == group
            ]

            values = subset[metric].dropna()

            means.append(
                float(values.mean())
                if len(values)
                else np.nan
            )

        bars = ax.bar(
            x + (index - 1) * width,
            means,
            width,
            label=metric.replace("_", " ").title(),
        )

        bar_labels = [
            f"{value:.3f}"
            if np.isfinite(value)
            else ""
            for value in means
        ]

        ax.bar_label(
            bars,
            labels=bar_labels,
            padding=3,
            fontsize=8,
        )

    ax.set_xticks(x)

    ax.set_xticklabels(
        [
            "Both correct",
            "ResNet50 only\ncorrect",
            "DenseNet121 only\ncorrect",
            "Both incorrect",
        ]
    )

    ax.set_ylim(0, 1.15)

    ax.set_ylabel(
        "Mean similarity score"
    )

    ax.set_title(
        "Grad-CAM Similarity by Prediction Group"
    )

    ax.legend()

    ax.grid(
        axis="y",
        alpha=0.25,
    )

    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def analyze_explanations(
    error_dir=None,
    output_dir=None,
    threshold=HEATMAP_THRESHOLD,
    alpha=OVERLAY_ALPHA,
    device=None,
):
    if not 0 < threshold <= 1:
        raise ValueError(
            "Threshold must be in the interval (0, 1]."
        )

    if not 0 <= alpha <= 1:
        raise ValueError(
            "Alpha must be between zero and one."
        )

    if error_dir is None:
        error_dir = find_latest_error_analysis()

    sources = resolve_experiment_sources(
        error_dir
    )

    candidates = load_candidates(
        sources["error_directory"]
    )

    if device is None:
        device = get_device()

    device = torch.device(device)

    if output_dir is None:
        run_id = datetime.now().strftime(
            "run_%Y%m%d_%H%M%S_%f"
        )

        output_dir = (
            EXPLANATION_ROOT / run_id
        )

    output_dir = Path(
        output_dir
    ).resolve()

    test_root = sources["test_directory"]

    dataset_root = test_root.parent

    if (
        output_dir == dataset_root
        or dataset_root in output_dir.parents
    ):
        raise ValueError(
            "Output directory cannot be inside the dataset."
        )

    output_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    images_dir = output_dir / "images"

    images_dir.mkdir()

    models = {}
    generators = {}

    similarity_records = []
    explanation_records = []

    print("\nGRAD-CAM EXPLANATION ANALYSIS")
    print("=" * 70)

    print("Device:", device)
    print("Candidates:", len(candidates))
    print("Activation threshold:", threshold)
    print("Evaluation run:", sources["evaluation_run"])

    try:
        for model_name in MODEL_NAMES:
            checkpoint_path = sources[
                "checkpoint_paths"
            ][model_name]

            model = load_model(
                model_name,
                checkpoint_path,
                device=device,
            )

            model.eval()

            models[model_name] = model

            generators[model_name] = GradCAM(
                model=model,
                target_layer=get_target_layer(
                    model,
                    model_name,
                ),
                device=device,
            )

            print(
                f"{model_name} checkpoint loaded."
            )

        for index, candidate in enumerate(
            candidates.to_dict("records"),
            start=1,
        ):
            candidate_id = candidate[
                "candidate_id"
            ]

            image_path = resolve_image_path(
                sources["test_directory"],
                candidate["image_path"],
            )

            original_image, image_tensor = (
                load_input_image(image_path)
            )

            candidate_dir = (
                images_dir / candidate_id
            )

            candidate_dir.mkdir()

            original_image.save(
                candidate_dir / "original.png"
            )

            common_results = {}
            predicted_results = {}

            target_class = int(
                candidate["common_target_label"]
            )

            for model_name in MODEL_NAMES:
                generator = generators[
                    model_name
                ]

                common_result = generator.generate(
                    image_tensor,
                    target_class=target_class,
                )

                verify_model_prediction(
                    common_result,
                    candidate[
                        f"{model_name}_predicted_label"
                    ],
                    candidate[
                        f"{model_name}_confidence"
                    ],
                )

                common_results[model_name] = (
                    common_result
                )

                predicted_class = common_result[
                    "predicted_class"
                ]

                if predicted_class == target_class:
                    predicted_result = common_result

                else:
                    predicted_result = generator.generate(
                        image_tensor,
                        target_class=predicted_class,
                    )

                predicted_results[model_name] = (
                    predicted_result
                )

                result_types = [
                    (
                        "common_target",
                        common_result,
                    ),
                    (
                        "predicted_class",
                        predicted_result,
                    ),
                ]

                for explanation_type, result in result_types:
                    prefix = (
                        f"{model_name}_{explanation_type}"
                    )

                    save_model_explanation(
                        original_image,
                        result,
                        candidate_dir,
                        prefix,
                        alpha=alpha,
                    )

                    explanation_records.append({
                        "candidate_id": candidate_id,
                        "image_path": candidate[
                            "image_path"
                        ],
                        "model": model_name,
                        "explanation_type":
                            explanation_type,
                        "true_class":
                            candidate["true_class"],
                        "comparison_group":
                            candidate["comparison_group"],
                        "predicted_class":
                            result["predicted_class_name"],
                        "target_class":
                            result["target_class_name"],
                        "confidence":
                            result["confidence"],
                        "target_probability":
                            result["target_probability"],
                        "target_logit":
                            result["target_logit"],
                        "is_degenerate":
                            result["is_degenerate"],
                        "heatmap_path": (
                            candidate_dir
                            / f"{prefix}_heatmap.npy"
                        ).relative_to(
                            output_dir
                        ).as_posix(),
                        "overlay_path": (
                            candidate_dir
                            / f"{prefix}_overlay.png"
                        ).relative_to(
                            output_dir
                        ).as_posix(),
                    })

            resnet_result = common_results[
                "resnet50"
            ]

            densenet_result = common_results[
                "densenet121"
            ]

            similarity = compare_heatmaps(
                resnet_result["heatmap"],
                densenet_result["heatmap"],
                threshold=threshold,
                first_degenerate=resnet_result[
                    "is_degenerate"
                ],
                second_degenerate=densenet_result[
                    "is_degenerate"
                ],
            )

            similarity_records.append({
                "candidate_id": candidate_id,
                "image_path": candidate[
                    "image_path"
                ],
                "true_class": candidate[
                    "true_class"
                ],
                "comparison_group": candidate[
                    "comparison_group"
                ],
                "target_class": CLASS_NAMES[
                    target_class
                ],
                "resnet50_degenerate":
                    resnet_result["is_degenerate"],
                "densenet121_degenerate":
                    densenet_result["is_degenerate"],
                "threshold": threshold,
                **similarity,
            })

            save_paired_visualization(
                original_image,
                common_results["resnet50"],
                common_results["densenet121"],
                candidate,
                candidate_dir
                / "common_target_comparison.png",
                explanation_type="common_target",
                alpha=alpha,
            )

            save_paired_visualization(
                original_image,
                predicted_results["resnet50"],
                predicted_results["densenet121"],
                candidate,
                candidate_dir
                / "predicted_class_comparison.png",
                explanation_type="predicted_class",
                alpha=alpha,
            )

            print(
                f"[{index}/{len(candidates)}] "
                f"{candidate_id} | "
                f"{candidate['true_class']} | "
                f"{candidate['comparison_group']} | "
                f"Valid comparison: "
                f"{similarity['valid_comparison']}",
                flush=True,
            )

    finally:
        for generator in generators.values():
            generator.close()

        generators.clear()
        models.clear()

        if device.type == "cuda":
            torch.cuda.empty_cache()

    similarity_frame = pd.DataFrame(
        similarity_records
    )

    explanation_frame = pd.DataFrame(
        explanation_records
    )

    similarity_frame.to_csv(
        output_dir / "heatmap_similarity.csv",
        index=False,
    )

    explanation_frame.to_csv(
        output_dir / "explanation_records.csv",
        index=False,
    )

    group_summary = create_group_summary(
        similarity_frame,
        "comparison_group",
    )

    group_summary.to_csv(
        output_dir / "similarity_by_group.csv",
        index=False,
    )

    class_summary = create_group_summary(
        similarity_frame,
        "true_class",
    )

    class_summary.to_csv(
        output_dir / "similarity_by_class.csv",
        index=False,
    )

    valid_frame = similarity_frame[
        similarity_frame["valid_comparison"]
    ]

    save_similarity_chart(
        similarity_frame,
        output_dir
        / "heatmap_similarity_distribution.png",
    )

    save_group_similarity_chart(
        similarity_frame,
        output_dir
        / "similarity_by_group.png",
    )

    summary = {
        "evaluation_run": sources[
            "evaluation_run"
        ],
        "error_analysis_directory": str(
            sources["error_directory"]
        ),
        "comparison_directory": str(
            sources["comparison_directory"]
        ),
        "output_directory": str(
            output_dir
        ),
        "device": str(device),
        "checkpoint_paths": {
            name: str(path)
            for name, path in sources[
                "checkpoint_paths"
            ].items()
        },
        "target_layers": {
            "resnet50": "layer4[-1]",
            "densenet121": "features.norm5",
        },
        "activation_threshold": threshold,
        "overlay_alpha": alpha,
        "total_candidates": len(candidates),
        "total_explanation_records":
            len(explanation_frame),
        "common_target_explanations": int(
            (
                explanation_frame["explanation_type"]
                == "common_target"
            ).sum()
        ),
        "predicted_class_explanations": int(
            (
                explanation_frame["explanation_type"]
                == "predicted_class"
            ).sum()
        ),
        "valid_heatmap_comparisons":
            len(valid_frame),
        "invalid_heatmap_comparisons":
            len(similarity_frame) - len(valid_frame),
        "degenerate_explanations": int(
            explanation_frame[
                "is_degenerate"
            ].sum()
        ),
        "similarity_statistics":
            summarize_similarity(valid_frame),
        "limitations": [
            "Heatmaps represent gradient-based spatial attribution.",
            "Similarity does not establish explanation correctness.",
            "Heatmap values are independently normalized.",
            "Overlap depends on the activation threshold.",
            "Degenerate heatmaps are excluded from similarity summaries.",
            "Candidate selection is stratified by class and prediction outcome.",
            "Results describe selected images rather than the full test population.",
            "Clinical localization requires independent expert annotations.",
        ],
    }

    write_json(
        summary,
        output_dir
        / "explanation_analysis_summary.json",
    )

    print("\nEXPLANATION ANALYSIS SUMMARY")
    print("=" * 70)

    print(
        "Total candidates:",
        summary["total_candidates"],
    )

    print(
        "Total explanation records:",
        summary["total_explanation_records"],
    )

    print(
        "Valid heatmap comparisons:",
        summary["valid_heatmap_comparisons"],
    )

    print(
        "Invalid heatmap comparisons:",
        summary["invalid_heatmap_comparisons"],
    )

    print(
        "Degenerate explanations:",
        summary["degenerate_explanations"],
    )

    print("\nMEAN COMMON-TARGET SIMILARITY")
    print("-" * 70)

    for metric, values in summary[
        "similarity_statistics"
    ].items():
        mean = values["mean"]

        formatted = (
            f"{mean:.4f}"
            if mean is not None
            else "N/A"
        )

        print(
            f"{metric:35s}: {formatted}"
        )

    print("\nOutput directory:", output_dir)
    print("EXPLANATION ANALYSIS COMPLETED")

    return summary


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Generate and compare Grad-CAM explanations."
        )
    )

    parser.add_argument(
        "--error-dir",
        type=Path,
        default=None,
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
    )

    parser.add_argument(
        "--threshold",
        type=float,
        default=HEATMAP_THRESHOLD,
    )

    parser.add_argument(
        "--alpha",
        type=float,
        default=OVERLAY_ALPHA,
    )

    args = parser.parse_args()

    analyze_explanations(
        error_dir=args.error_dir,
        output_dir=args.output_dir,
        threshold=args.threshold,
        alpha=args.alpha,
    )


if __name__ == "__main__":
    main()
