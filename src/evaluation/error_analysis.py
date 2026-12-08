
"""Analyze classification errors and select Grad-CAM candidates."""

import argparse
import json
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import CLASS_NAMES, SEED, SPLIT_ROOT

from src.evaluation.compare import (
    compare_models,
    COMPARISON_ROOT,
    MODEL_NAMES,
    EXPECTED_TEST_SAMPLES,
)


ROOT = Path(__file__).resolve().parents[2]

ERROR_ANALYSIS_ROOT = ROOT / "outputs" / "error_analysis"

TEST_ROOT = SPLIT_ROOT / "test"

COMPARISON_GROUPS = (
    "both_correct",
    "resnet50_only_correct",
    "densenet121_only_correct",
    "both_incorrect",
)

CONFIDENCE_THRESHOLD = 0.90

SAMPLES_PER_GROUP_CLASS = 3


def find_latest_comparison(comparison_root=COMPARISON_ROOT):
    comparison_root = Path(comparison_root)

    if not comparison_root.is_dir():
        raise FileNotFoundError(comparison_root)

    runs = [
        path
        for path in comparison_root.glob("run_*")
        if path.is_dir()
        and (path / "paired_predictions.csv").is_file()
        and (path / "comparison_summary.json").is_file()
    ]

    if not runs:
        raise FileNotFoundError(
            "No completed model comparison found."
        )

    return sorted(
        runs,
        key=lambda path: path.name,
    )[-1]


def load_paired_predictions(
    comparison_dir,
    expected_samples=EXPECTED_TEST_SAMPLES,
):
    comparison_dir = Path(comparison_dir)

    path = comparison_dir / "paired_predictions.csv"

    if not path.is_file():
        raise FileNotFoundError(path)

    frame = pd.read_csv(
        path,
        dtype={"image_path": str},
    )

    required = {
        "image_path",
        "true_label",
        "true_class",
        "resnet50_predicted_label",
        "resnet50_predicted_class",
        "resnet50_confidence",
        "densenet121_predicted_label",
        "densenet121_predicted_class",
        "densenet121_confidence",
        "comparison_group",
    }

    missing = required - set(frame.columns)

    if missing:
        raise ValueError(
            f"Missing columns: {sorted(missing)}"
        )

    if frame.empty:
        raise ValueError("Paired predictions are empty.")

    if (
        expected_samples is not None
        and len(frame) != expected_samples
    ):
        raise ValueError(
            f"Expected {expected_samples} paired predictions, "
            f"found {len(frame)}."
        )

    if frame[list(required)].isna().any().any():
        raise ValueError("Missing prediction values.")

    if frame["image_path"].duplicated().any():
        raise ValueError("Duplicate image paths detected.")

    valid_labels = set(range(len(CLASS_NAMES)))

    label_mapping = dict(enumerate(CLASS_NAMES))

    if set(frame["true_label"]) != valid_labels:
        raise ValueError("Invalid or missing true labels.")

    if not frame["true_class"].equals(
        frame["true_label"].map(label_mapping)
    ):
        raise ValueError("True class mapping mismatch.")

    for model_name in MODEL_NAMES:
        predicted_label = f"{model_name}_predicted_label"
        predicted_class = f"{model_name}_predicted_class"
        confidence = f"{model_name}_confidence"

        if not set(frame[predicted_label]).issubset(
            valid_labels
        ):
            raise ValueError("Invalid predicted labels.")

        if not frame[predicted_class].equals(
            frame[predicted_label].map(label_mapping)
        ):
            raise ValueError("Predicted class mapping mismatch.")

        values = frame[confidence].to_numpy(dtype=float)

        if (
            not np.isfinite(values).all()
            or np.any(values < 0)
            or np.any(values > 1)
        ):
            raise ValueError("Invalid confidence values.")

        frame[f"{model_name}_correct"] = (
            frame["true_label"] == frame[predicted_label]
        )

    r = frame["resnet50_correct"]
    d = frame["densenet121_correct"]

    expected_groups = np.select(
        [
            r & d,
            r & ~d,
            ~r & d,
            ~r & ~d,
        ],
        COMPARISON_GROUPS,
        default="unknown",
    )

    if not np.array_equal(
        expected_groups,
        frame["comparison_group"].to_numpy(),
    ):
        raise ValueError("Comparison group mismatch.")

    frame["prediction_agreement"] = (
        frame["resnet50_predicted_label"]
        == frame["densenet121_predicted_label"]
    )

    return frame.sort_values(
        "image_path"
    ).reset_index(drop=True)


def validate_image_paths(frame, test_root=TEST_ROOT):
    test_root = Path(test_root).resolve()

    if not test_root.is_dir():
        raise FileNotFoundError(test_root)

    for row in frame.itertuples(index=False):
        relative_path = Path(row.image_path)

        if relative_path.is_absolute():
            raise ValueError(
                f"Expected relative image path: {relative_path}"
            )

        image_path = (test_root / relative_path).resolve()

        if test_root not in image_path.parents:
            raise ValueError(
                f"Image path outside test directory: {image_path}"
            )

        if not image_path.is_file():
            raise FileNotFoundError(image_path)

        if relative_path.parts[0] != row.true_class:
            raise ValueError(
                f"Image directory and true class differ: {image_path}"
            )

    return True


def extract_model_errors(
    frame,
    model_name,
    confidence_threshold=CONFIDENCE_THRESHOLD,
):
    if model_name not in MODEL_NAMES:
        raise ValueError(
            f"Unsupported model: {model_name}"
        )

    errors = frame[
        ~frame[f"{model_name}_correct"]
    ].copy()

    errors = errors[[
        "image_path",
        "true_label",
        "true_class",
        f"{model_name}_predicted_label",
        f"{model_name}_predicted_class",
        f"{model_name}_confidence",
        "comparison_group",
    ]]

    errors = errors.rename(columns={
        f"{model_name}_predicted_label": "predicted_label",
        f"{model_name}_predicted_class": "predicted_class",
        f"{model_name}_confidence": "confidence",
    })

    errors.insert(0, "model", model_name)

    errors["high_confidence_error"] = (
        errors["confidence"] >= confidence_threshold
    )

    return errors.sort_values(
        ["confidence", "image_path"],
        ascending=[False, True],
    ).reset_index(drop=True)


def calculate_class_error_rates(frame):
    records = []

    for model_name in MODEL_NAMES:
        for class_name in CLASS_NAMES:
            subset = frame[
                frame["true_class"] == class_name
            ]

            total = len(subset)

            correct = int(
                subset[f"{model_name}_correct"].sum()
            )

            incorrect = total - correct

            records.append({
                "model": model_name,
                "class_name": class_name,
                "total_images": total,
                "correct_predictions": correct,
                "incorrect_predictions": incorrect,
                "error_rate": (
                    incorrect / total if total else 0.0
                ),
                "recall": (
                    correct / total if total else 0.0
                ),
            })

    return pd.DataFrame(records)


def calculate_error_patterns(errors):
    records = []

    for model_name in MODEL_NAMES:
        subset = errors[
            errors["model"] == model_name
        ]

        for true_class in CLASS_NAMES:
            for predicted_class in CLASS_NAMES:
                if true_class == predicted_class:
                    continue

                selected = subset[
                    (subset["true_class"] == true_class)
                    & (
                        subset["predicted_class"]
                        == predicted_class
                    )
                ]

                records.append({
                    "model": model_name,
                    "true_class": true_class,
                    "predicted_class": predicted_class,
                    "error_count": len(selected),
                    "mean_confidence": (
                        float(selected["confidence"].mean())
                        if len(selected)
                        else None
                    ),
                    "high_confidence_errors": int(
                        selected["high_confidence_error"].sum()
                    ),
                })

    return pd.DataFrame(records)


def calculate_confidence_summary(
    frame,
    confidence_threshold=CONFIDENCE_THRESHOLD,
):
    records = []

    for model_name in MODEL_NAMES:
        confidence = f"{model_name}_confidence"
        correct_column = f"{model_name}_correct"

        correct = frame[frame[correct_column]]

        incorrect = frame[~frame[correct_column]]

        high_confidence_errors = incorrect[
            incorrect[confidence] >= confidence_threshold
        ]

        records.append({
            "model": model_name,
            "total_predictions": len(frame),
            "correct_predictions": len(correct),
            "incorrect_predictions": len(incorrect),
            "mean_correct_confidence": (
                float(correct[confidence].mean())
                if len(correct)
                else None
            ),
            "mean_incorrect_confidence": (
                float(incorrect[confidence].mean())
                if len(incorrect)
                else None
            ),
            "high_confidence_error_count": len(
                high_confidence_errors
            ),
            "high_confidence_threshold": confidence_threshold,
            "high_confidence_error_fraction": (
                len(high_confidence_errors) / len(incorrect)
                if len(incorrect)
                else None
            ),
        })

    return records


def select_gradcam_candidates(
    frame,
    samples_per_group_class=SAMPLES_PER_GROUP_CLASS,
    seed=SEED,
):
    if samples_per_group_class < 1:
        raise ValueError(
            "Samples per group and class must be positive."
        )

    rng = np.random.default_rng(seed)

    selected = []

    coverage = []

    for group in COMPARISON_GROUPS:
        for class_name in CLASS_NAMES:
            subset = frame[
                (frame["comparison_group"] == group)
                & (frame["true_class"] == class_name)
            ].sort_values("image_path")

            available = len(subset)

            count = min(
                samples_per_group_class,
                available,
            )

            coverage.append({
                "comparison_group": group,
                "true_class": class_name,
                "available_images": available,
                "selected_images": count,
            })

            if count == 0:
                continue

            indices = rng.choice(
                available,
                size=count,
                replace=False,
            )

            selected.append(
                subset.iloc[indices].copy()
            )

    if not selected:
        raise RuntimeError(
            "No Grad-CAM candidates could be selected."
        )

    candidates = pd.concat(
        selected,
        ignore_index=True,
    )

    candidates = candidates.sort_values(
        [
            "comparison_group",
            "true_class",
            "image_path",
        ]
    ).reset_index(drop=True)

    candidates.insert(
        0,
        "candidate_id",
        [
            f"CAM_{index:03d}"
            for index in range(1, len(candidates) + 1)
        ],
    )

    candidates["selection_seed"] = seed

    candidates["selection_method"] = (
        "stratified_random_without_replacement"
    )

    candidates["common_target_label"] = (
        candidates["true_label"]
    )

    candidates["common_target_class"] = (
        candidates["true_class"]
    )

    if candidates["image_path"].duplicated().any():
        raise RuntimeError(
            "Duplicate Grad-CAM candidates detected."
        )

    return candidates, pd.DataFrame(coverage)


def save_class_error_chart(class_errors, output_path):
    x = np.arange(len(CLASS_NAMES))
    width = 0.36

    fig, ax = plt.subplots(figsize=(9, 5))

    for index, model_name in enumerate(MODEL_NAMES):
        subset = class_errors[
            class_errors["model"] == model_name
        ].set_index("class_name")

        values = subset.loc[
            CLASS_NAMES, "error_rate"
        ].to_numpy() * 100

        bars = ax.bar(
            x + (index - 0.5) * width,
            values,
            width,
            label=model_name,
        )

        ax.bar_label(
            bars,
            fmt="%.1f%%",
            padding=3,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(CLASS_NAMES)

    maximum = float(
        class_errors["error_rate"].max() * 100
    )

    ax.set_ylim(0, max(10, maximum * 1.25))
    ax.set_ylabel("Error rate (%)")
    ax.set_title("Class-wise Classification Error Rates")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def save_error_pattern_chart(patterns, output_path):
    pairs = [
        (true_class, predicted_class)
        for true_class in CLASS_NAMES
        for predicted_class in CLASS_NAMES
        if true_class != predicted_class
    ]

    labels = [
        f"{true_class} -> {predicted_class}"
        for true_class, predicted_class in pairs
    ]

    y = np.arange(len(pairs))
    width = 0.36

    fig, ax = plt.subplots(figsize=(11, 6))

    for index, model_name in enumerate(MODEL_NAMES):
        subset = patterns[
            patterns["model"] == model_name
        ]

        values = [
            int(
                subset.loc[
                    (subset["true_class"] == true_class)
                    & (
                        subset["predicted_class"]
                        == predicted_class
                    ),
                    "error_count",
                ].sum()
            )
            for true_class, predicted_class in pairs
        ]

        bars = ax.barh(
            y + (index - 0.5) * width,
            values,
            width,
            label=model_name,
        )

        ax.bar_label(
            bars,
            padding=3,
        )

    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Number of incorrect predictions")
    ax.set_title("Misclassification Patterns")
    ax.legend()
    ax.invert_yaxis()
    ax.margins(x=0.15)

    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def save_confidence_chart(frame, output_path):
    fig, ax = plt.subplots(figsize=(9, 5))

    values = []
    labels = []

    for model_name in MODEL_NAMES:
        for correct in (True, False):
            subset = frame[
                frame[f"{model_name}_correct"] == correct
            ]

            if subset.empty:
                continue

            values.append(
                subset[f"{model_name}_confidence"].to_numpy()
            )

            outcome = "Correct" if correct else "Incorrect"

            labels.append(
                f"{model_name}\n{outcome}"
            )

    ax.boxplot(
        values,
        showmeans=True,
    )

    ax.set_xticks(
        np.arange(1, len(labels) + 1)
    )

    ax.set_xticklabels(labels)

    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Predicted class probability")
    ax.set_title("Prediction Confidence by Outcome")
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def analyze_errors(
    comparison_dir=None,
    output_dir=None,
    test_root=TEST_ROOT,
    confidence_threshold=CONFIDENCE_THRESHOLD,
    samples_per_group_class=SAMPLES_PER_GROUP_CLASS,
    expected_samples=EXPECTED_TEST_SAMPLES,
    seed=SEED,
):
    if not 0 <= confidence_threshold <= 1:
        raise ValueError(
            "Confidence threshold must be between zero and one."
        )

    if comparison_dir is None:
        comparison_dir = find_latest_comparison()

    comparison_dir = Path(comparison_dir).resolve()

    frame = load_paired_predictions(
        comparison_dir,
        expected_samples=expected_samples,
    )

    validate_image_paths(
        frame,
        test_root=test_root,
    )

    errors = pd.concat(
        [
            extract_model_errors(
                frame,
                model_name,
                confidence_threshold,
            )
            for model_name in MODEL_NAMES
        ],
        ignore_index=True,
    )

    class_errors = calculate_class_error_rates(frame)

    patterns = calculate_error_patterns(errors)

    confidence_summary = calculate_confidence_summary(
        frame,
        confidence_threshold,
    )

    candidates, coverage = select_gradcam_candidates(
        frame,
        samples_per_group_class=samples_per_group_class,
        seed=seed,
    )

    if output_dir is None:
        run_id = datetime.now().strftime(
            "run_%Y%m%d_%H%M%S_%f"
        )

        output_dir = ERROR_ANALYSIS_ROOT / run_id

    output_dir = Path(output_dir).resolve()

    output_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    for model_name in MODEL_NAMES:
        errors[
            errors["model"] == model_name
        ].to_csv(
            output_dir / f"{model_name}_errors.csv",
            index=False,
        )

    errors.to_csv(
        output_dir / "all_model_errors.csv",
        index=False,
    )

    errors[
        errors["high_confidence_error"]
    ].to_csv(
        output_dir / "high_confidence_errors.csv",
        index=False,
    )

    frame[
        frame["comparison_group"] == "both_incorrect"
    ].to_csv(
        output_dir / "shared_errors.csv",
        index=False,
    )

    frame[
        frame["comparison_group"].isin([
            "resnet50_only_correct",
            "densenet121_only_correct",
        ])
    ].to_csv(
        output_dir / "model_specific_errors.csv",
        index=False,
    )

    class_errors.to_csv(
        output_dir / "class_error_rates.csv",
        index=False,
    )

    patterns.to_csv(
        output_dir / "misclassification_patterns.csv",
        index=False,
    )

    pd.DataFrame(confidence_summary).to_csv(
        output_dir / "confidence_summary.csv",
        index=False,
    )

    candidates.to_csv(
        output_dir / "gradcam_candidates.csv",
        index=False,
    )

    coverage.to_csv(
        output_dir / "gradcam_selection_coverage.csv",
        index=False,
    )

    group_counts = {
        group: int(
            (frame["comparison_group"] == group).sum()
        )
        for group in COMPARISON_GROUPS
    }

    candidate_counts = {
        group: int(
            (
                candidates["comparison_group"] == group
            ).sum()
        )
        for group in COMPARISON_GROUPS
    }

    summary = {
        "comparison_directory": str(comparison_dir),
        "output_directory": str(output_dir),
        "test_directory": str(Path(test_root).resolve()),
        "total_test_images": len(frame),
        "total_model_predictions": len(frame) * len(MODEL_NAMES),
        "total_error_events": len(errors),
        "unique_misclassified_images": int(
            (
                ~frame["resnet50_correct"]
                | ~frame["densenet121_correct"]
            ).sum()
        ),
        "comparison_groups": group_counts,
        "confidence_threshold": confidence_threshold,
        "high_confidence_error_events": int(
            errors["high_confidence_error"].sum()
        ),
        "confidence_summary": confidence_summary,
        "gradcam_selection": {
            "seed": seed,
            "samples_per_group_class": samples_per_group_class,
            "total_candidates": len(candidates),
            "group_counts": candidate_counts,
            "selection_method":
                "stratified_random_without_replacement",
            "common_target": "true_class",
        },
        "limitations": [
            "Softmax confidence is not a calibrated clinical probability.",
            "Errors are measured against dataset labels.",
            "Grad-CAM candidates are selected for comparative analysis.",
            "Selected examples do not establish population-level explanation quality.",
        ],
    }

    with (
        output_dir / "error_analysis_summary.json"
    ).open("w", encoding="utf-8") as file:
        json.dump(
            summary,
            file,
            indent=4,
            allow_nan=False,
        )

    save_class_error_chart(
        class_errors,
        output_dir / "class_error_rates.png",
    )

    save_error_pattern_chart(
        patterns,
        output_dir / "misclassification_patterns.png",
    )

    save_confidence_chart(
        frame,
        output_dir / "confidence_distribution.png",
    )

    print("\nMODEL ERROR ANALYSIS")
    print("=" * 65)

    print("Test images:", len(frame))
    print("Total model predictions:", len(frame) * 2)
    print("Image path verification: PASSED")

    for record in confidence_summary:
        print(f"\n{record['model'].upper()}")

        print(
            "Correct predictions:",
            record["correct_predictions"],
        )

        print(
            "Incorrect predictions:",
            record["incorrect_predictions"],
        )

        print(
            "High-confidence errors:",
            record["high_confidence_error_count"],
        )

        print(
            "Mean correct confidence:",
            record["mean_correct_confidence"],
        )

        print(
            "Mean incorrect confidence:",
            record["mean_incorrect_confidence"],
        )

    print("\nCLASS-WISE ERROR RATES")
    print("-" * 65)

    for row in class_errors.itertuples(index=False):
        print(
            f"{row.model:14s} | "
            f"{row.class_name:17s} | "
            f"{row.incorrect_predictions:3d}/"
            f"{row.total_images:3d} | "
            f"{row.error_rate:.2%}"
        )

    print("\nPAIRED ERROR GROUPS")
    print("-" * 65)

    for group, count in group_counts.items():
        print(f"{group}: {count}")

    print("\nGRAD-CAM CANDIDATE SELECTION")
    print("-" * 65)

    print("Selection seed:", seed)

    print(
        "Maximum samples per group and class:",
        samples_per_group_class,
    )

    for group, count in candidate_counts.items():
        print(f"{group}: {count}")

    print("Total Grad-CAM candidates:", len(candidates))

    print("\nOutput directory:", output_dir)
    print("ERROR ANALYSIS COMPLETED")

    return summary


def main():
    parser = argparse.ArgumentParser(
        description="Analyze model classification errors."
    )

    parser.add_argument(
        "--comparison-dir",
        type=Path,
        default=None,
    )

    parser.add_argument(
        "--confidence-threshold",
        type=float,
        default=CONFIDENCE_THRESHOLD,
    )

    parser.add_argument(
        "--samples-per-group-class",
        type=int,
        default=SAMPLES_PER_GROUP_CLASS,
    )

    parser.add_argument(
        "--expected-samples",
        type=int,
        default=EXPECTED_TEST_SAMPLES,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=SEED,
    )

    args = parser.parse_args()

    analyze_errors(
        comparison_dir=args.comparison_dir,
        confidence_threshold=args.confidence_threshold,
        samples_per_group_class=args.samples_per_group_class,
        expected_samples=args.expected_samples,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
