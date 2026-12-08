
"""Compare ResNet50 and DenseNet121 test predictions."""

import argparse
import json
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scipy.stats import binomtest
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    roc_auc_score,
)

from src.config import CLASS_NAMES, NUM_CLASSES


ROOT = Path(__file__).resolve().parents[2]

EVALUATION_ROOT = ROOT / "outputs" / "evaluation"

COMPARISON_ROOT = ROOT / "outputs" / "model_comparison"

MODEL_NAMES = ("resnet50", "densenet121")

EXPECTED_TEST_SAMPLES = 523

PROBABILITY_COLUMNS = [
    "prob_" + name.lower().replace(" ", "_")
    for name in CLASS_NAMES
]

METRIC_NAMES = [
    "accuracy",
    "balanced_accuracy",
    "macro_precision",
    "macro_recall",
    "macro_f1",
    "weighted_f1",
    "macro_roc_auc",
]


def find_latest_paired_run(evaluation_root=EVALUATION_ROOT):
    evaluation_root = Path(evaluation_root)

    runs = {}

    for model_name in MODEL_NAMES:
        model_dir = evaluation_root / model_name

        if not model_dir.is_dir():
            raise FileNotFoundError(model_dir)

        runs[model_name] = {
            path.name
            for path in model_dir.glob("run_*")
            if path.is_dir()
            and (path / "predictions.csv").is_file()
            and (path / "evaluation_summary.json").is_file()
        }

    common_runs = (
        runs["resnet50"] & runs["densenet121"]
    )

    if not common_runs:
        raise FileNotFoundError(
            "No completed paired evaluation run found. "
            "Evaluate both models together first."
        )

    return sorted(common_runs)[-1]


def load_predictions(
    prediction_path,
    expected_samples=EXPECTED_TEST_SAMPLES,
):
    prediction_path = Path(prediction_path)

    if not prediction_path.is_file():
        raise FileNotFoundError(prediction_path)

    frame = pd.read_csv(
        prediction_path,
        dtype={"image_path": str},
    )

    required_columns = {
        "image_path",
        "true_label",
        "predicted_label",
        "true_class",
        "predicted_class",
        "confidence",
        "correct",
        *PROBABILITY_COLUMNS,
    }

    missing = required_columns - set(frame.columns)

    if missing:
        raise ValueError(
            f"Missing prediction columns: {sorted(missing)}"
        )

    if frame.empty:
        raise ValueError("Prediction file is empty.")

    if (
        expected_samples is not None
        and len(frame) != expected_samples
    ):
        raise ValueError(
            f"Expected {expected_samples} predictions, "
            f"found {len(frame)}."
        )

    if frame[list(required_columns)].isna().any().any():
        raise ValueError("Missing prediction values.")

    if frame["image_path"].duplicated().any():
        raise ValueError("Duplicate image paths detected.")

    valid_labels = set(range(NUM_CLASSES))

    for column in ("true_label", "predicted_label"):
        if not set(frame[column]).issubset(valid_labels):
            raise ValueError(
                f"Invalid labels in {column}."
            )

        frame[column] = frame[column].astype(int)

    if set(frame["true_label"]) != valid_labels:
        raise ValueError(
            "One or more test classes are missing."
        )

    expected_true_classes = frame["true_label"].map(
        dict(enumerate(CLASS_NAMES))
    )

    expected_predicted_classes = frame[
        "predicted_label"
    ].map(dict(enumerate(CLASS_NAMES)))

    if not frame["true_class"].equals(
        expected_true_classes
    ):
        raise ValueError("True class mapping mismatch.")

    if not frame["predicted_class"].equals(
        expected_predicted_classes
    ):
        raise ValueError("Predicted class mapping mismatch.")

    probabilities = frame[
        PROBABILITY_COLUMNS
    ].to_numpy(dtype=float)

    if not np.isfinite(probabilities).all():
        raise ValueError("Non-finite probabilities detected.")

    if np.any(probabilities < 0) or np.any(probabilities > 1):
        raise ValueError("Invalid probability range.")

    if not np.allclose(
        probabilities.sum(axis=1),
        1.0,
        atol=1e-5,
    ):
        raise ValueError(
            "Class probabilities do not sum to one."
        )

    if not np.array_equal(
        probabilities.argmax(axis=1),
        frame["predicted_label"].to_numpy(),
    ):
        raise ValueError("Predicted labels do not match probabilities.")

    expected_correct = (
        frame["true_label"] == frame["predicted_label"]
    ).astype(int)

    if not np.array_equal(
        expected_correct.to_numpy(),
        frame["correct"].to_numpy(),
    ):
        raise ValueError("Incorrect correctness indicators.")

    expected_confidence = probabilities[
        np.arange(len(frame)),
        frame["predicted_label"].to_numpy(),
    ]

    if not np.allclose(
        expected_confidence,
        frame["confidence"].to_numpy(dtype=float),
        atol=1e-5,
    ):
        raise ValueError("Prediction confidence mismatch.")

    return frame.sort_values(
        "image_path"
    ).reset_index(drop=True)


def calculate_performance(frame):
    y_true = frame["true_label"].to_numpy()
    y_pred = frame["predicted_label"].to_numpy()

    y_prob = frame[
        PROBABILITY_COLUMNS
    ].to_numpy(dtype=float)

    labels = list(range(NUM_CLASSES))

    return {
        "total_samples": int(len(frame)),
        "correct_predictions": int(
            (y_true == y_pred).sum()
        ),
        "incorrect_predictions": int(
            (y_true != y_pred).sum()
        ),
        "accuracy": float(
            accuracy_score(y_true, y_pred)
        ),
        "balanced_accuracy": float(
            balanced_accuracy_score(y_true, y_pred)
        ),
        "macro_precision": float(
            precision_score(
                y_true,
                y_pred,
                labels=labels,
                average="macro",
                zero_division=0,
            )
        ),
        "macro_recall": float(
            recall_score(
                y_true,
                y_pred,
                labels=labels,
                average="macro",
                zero_division=0,
            )
        ),
        "macro_f1": float(
            f1_score(
                y_true,
                y_pred,
                labels=labels,
                average="macro",
                zero_division=0,
            )
        ),
        "weighted_f1": float(
            f1_score(
                y_true,
                y_pred,
                labels=labels,
                average="weighted",
                zero_division=0,
            )
        ),
        "macro_roc_auc": float(
            roc_auc_score(
                y_true,
                y_prob,
                labels=labels,
                multi_class="ovr",
                average="macro",
            )
        ),
    }


def align_predictions(resnet, densenet):
    if set(resnet["image_path"]) != set(
        densenet["image_path"]
    ):
        raise ValueError(
            "Models were evaluated on different image sets."
        )

    merged = resnet.merge(
        densenet,
        on="image_path",
        suffixes=("_resnet50", "_densenet121"),
        validate="one_to_one",
    )

    if not np.array_equal(
        merged["true_label_resnet50"],
        merged["true_label_densenet121"],
    ):
        raise ValueError(
            "True labels differ between model predictions."
        )

    paired = pd.DataFrame({
        "image_path": merged["image_path"],
        "true_label": merged["true_label_resnet50"],
        "true_class": merged["true_class_resnet50"],
        "resnet50_predicted_label":
            merged["predicted_label_resnet50"],
        "resnet50_predicted_class":
            merged["predicted_class_resnet50"],
        "resnet50_confidence":
            merged["confidence_resnet50"],
        "densenet121_predicted_label":
            merged["predicted_label_densenet121"],
        "densenet121_predicted_class":
            merged["predicted_class_densenet121"],
        "densenet121_confidence":
            merged["confidence_densenet121"],
    })

    for column in PROBABILITY_COLUMNS:
        paired[f"resnet50_{column}"] = merged[
            f"{column}_resnet50"
        ]

        paired[f"densenet121_{column}"] = merged[
            f"{column}_densenet121"
        ]

    paired["resnet50_correct"] = (
        paired["true_label"]
        == paired["resnet50_predicted_label"]
    )

    paired["densenet121_correct"] = (
        paired["true_label"]
        == paired["densenet121_predicted_label"]
    )

    paired["prediction_agreement"] = (
        paired["resnet50_predicted_label"]
        == paired["densenet121_predicted_label"]
    )

    r = paired["resnet50_correct"]
    d = paired["densenet121_correct"]

    paired["comparison_group"] = np.select(
        [
            r & d,
            r & ~d,
            ~r & d,
            ~r & ~d,
        ],
        [
            "both_correct",
            "resnet50_only_correct",
            "densenet121_only_correct",
            "both_incorrect",
        ],
        default="unknown",
    )

    return paired.sort_values(
        "image_path"
    ).reset_index(drop=True)


def calculate_agreement(paired):
    total = len(paired)

    counts = paired[
        "comparison_group"
    ].value_counts()

    agreement = int(
        paired["prediction_agreement"].sum()
    )

    both_incorrect = paired[
        paired["comparison_group"] == "both_incorrect"
    ]

    kappa = cohen_kappa_score(
        paired["resnet50_predicted_label"],
        paired["densenet121_predicted_label"],
        labels=list(range(NUM_CLASSES)),
    )

    return {
        "total_samples": total,
        "agreement_count": agreement,
        "disagreement_count": total - agreement,
        "agreement_rate": agreement / total,
        "disagreement_rate": (total - agreement) / total,
        "cohens_kappa": (
            float(kappa) if np.isfinite(kappa) else None
        ),
        "both_correct": int(
            counts.get("both_correct", 0)
        ),
        "resnet50_only_correct": int(
            counts.get("resnet50_only_correct", 0)
        ),
        "densenet121_only_correct": int(
            counts.get("densenet121_only_correct", 0)
        ),
        "both_incorrect": int(
            counts.get("both_incorrect", 0)
        ),
        "both_incorrect_same_prediction": int(
            both_incorrect["prediction_agreement"].sum()
        ),
        "both_incorrect_different_prediction": int(
            (~both_incorrect["prediction_agreement"]).sum()
        ),
    }


def calculate_mcnemar_test(agreement, alpha=0.05):
    if not 0 < alpha < 1:
        raise ValueError("Alpha must be between zero and one.")

    b = agreement["resnet50_only_correct"]
    c = agreement["densenet121_only_correct"]

    discordant = b + c

    p_value = (
        float(
            binomtest(
                b,
                n=discordant,
                p=0.5,
                alternative="two-sided",
            ).pvalue
        )
        if discordant > 0
        else 1.0
    )

    return {
        "test": "Exact McNemar test",
        "resnet50_only_correct": b,
        "densenet121_only_correct": c,
        "discordant_correctness_pairs": discordant,
        "p_value": p_value,
        "alpha": alpha,
        "statistically_significant": p_value < alpha,
        "interpretation": (
            "Evidence of different classification correctness rates."
            if p_value < alpha
            else "Insufficient evidence of different correctness rates."
        ),
    }


def paired_bootstrap_accuracy(
    paired,
    iterations=10000,
    seed=42,
):
    if iterations < 1:
        raise ValueError("Iterations must be positive.")

    differences = (
        paired["densenet121_correct"].astype(int)
        - paired["resnet50_correct"].astype(int)
    ).to_numpy()

    rng = np.random.default_rng(seed)

    estimates = np.empty(iterations)

    for index in range(iterations):
        sample = rng.choice(
            differences,
            size=len(differences),
            replace=True,
        )

        estimates[index] = sample.mean()

    lower, upper = np.percentile(
        estimates,
        [2.5, 97.5],
    )

    return {
        "difference": float(differences.mean()),
        "direction": "DenseNet121 minus ResNet50",
        "confidence_level": 0.95,
        "ci_lower": float(lower),
        "ci_upper": float(upper),
        "bootstrap_iterations": iterations,
        "seed": seed,
        "sampling_unit": "image",
    }


def calculate_class_comparison(paired):
    records = []

    y_true = paired["true_label"].to_numpy()

    for index, class_name in enumerate(CLASS_NAMES):
        for model_name in MODEL_NAMES:
            y_pred = paired[
                f"{model_name}_predicted_label"
            ].to_numpy()

            true_positive = int(
                ((y_true == index) & (y_pred == index)).sum()
            )

            false_positive = int(
                ((y_true != index) & (y_pred == index)).sum()
            )

            false_negative = int(
                ((y_true == index) & (y_pred != index)).sum()
            )

            true_negative = int(
                ((y_true != index) & (y_pred != index)).sum()
            )

            precision = true_positive / max(
                true_positive + false_positive, 1
            )

            recall = true_positive / max(
                true_positive + false_negative, 1
            )

            specificity = true_negative / max(
                true_negative + false_positive, 1
            )

            f1 = (
                2 * precision * recall / (precision + recall)
                if precision + recall > 0
                else 0.0
            )

            records.append({
                "model": model_name,
                "class_name": class_name,
                "support": int((y_true == index).sum()),
                "precision": precision,
                "recall": recall,
                "specificity": specificity,
                "f1_score": f1,
                "true_positives": true_positive,
                "false_positives": false_positive,
                "false_negatives": false_negative,
                "true_negatives": true_negative,
            })

    return pd.DataFrame(records)


def save_performance_chart(performance, output_path):
    x = np.arange(len(METRIC_NAMES))
    width = 0.36

    fig, ax = plt.subplots(figsize=(12, 6))

    for index, model_name in enumerate(MODEL_NAMES):
        values = [
            performance[model_name][metric]
            for metric in METRIC_NAMES
        ]

        bars = ax.bar(
            x + (index - 0.5) * width,
            values,
            width,
            label=model_name,
        )

        ax.bar_label(
            bars,
            fmt="%.3f",
            padding=3,
            fontsize=8,
        )

    ax.set_xticks(x)

    ax.set_xticklabels(
        [name.replace("_", " ").title()
         for name in METRIC_NAMES],
        rotation=25,
        ha="right",
    )

    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Score")
    ax.set_title("Test Performance: ResNet50 vs DenseNet121")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def save_agreement_chart(agreement, output_path):
    keys = [
        "both_correct",
        "resnet50_only_correct",
        "densenet121_only_correct",
        "both_incorrect",
    ]

    labels = [
        "Both correct",
        "ResNet50 only correct",
        "DenseNet121 only correct",
        "Both incorrect",
    ]

    values = [agreement[key] for key in keys]

    fig, ax = plt.subplots(figsize=(9, 5))

    bars = ax.barh(labels, values)

    ax.bar_label(bars, padding=4)

    ax.set_xlim(0, max(values) * 1.2)
    ax.set_xlabel("Number of test images")
    ax.set_title("Paired Prediction Outcomes")
    ax.invert_yaxis()

    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def save_class_comparison_chart(class_results, output_path):
    x = np.arange(len(CLASS_NAMES))
    width = 0.36

    fig, ax = plt.subplots(figsize=(9, 5))

    for index, model_name in enumerate(MODEL_NAMES):
        rows = class_results[
            class_results["model"] == model_name
        ].set_index("class_name")

        values = rows.loc[
            CLASS_NAMES, "f1_score"
        ].to_numpy()

        bars = ax.bar(
            x + (index - 0.5) * width,
            values,
            width,
            label=model_name,
        )

        ax.bar_label(
            bars,
            fmt="%.3f",
            padding=3,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(CLASS_NAMES)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("F1-score")
    ax.set_title("Class-wise F1-score Comparison")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def compare_models(
    evaluation_run=None,
    evaluation_root=EVALUATION_ROOT,
    output_dir=None,
    expected_samples=EXPECTED_TEST_SAMPLES,
    seed=42,
):
    evaluation_root = Path(evaluation_root)

    if evaluation_run is None:
        evaluation_run = find_latest_paired_run(
            evaluation_root
        )

    if Path(evaluation_run).name != evaluation_run:
        raise ValueError("Invalid evaluation run name.")

    prediction_files = {
        model_name: (
            evaluation_root
            / model_name
            / evaluation_run
            / "predictions.csv"
        )
        for model_name in MODEL_NAMES
    }

    frames = {
        model_name: load_predictions(
            path,
            expected_samples=expected_samples,
        )
        for model_name, path in prediction_files.items()
    }

    paired = align_predictions(
        frames["resnet50"],
        frames["densenet121"],
    )

    performance = {
        model_name: calculate_performance(frame)
        for model_name, frame in frames.items()
    }

    agreement = calculate_agreement(paired)

    statistical_test = calculate_mcnemar_test(
        agreement
    )

    confidence_interval = paired_bootstrap_accuracy(
        paired,
        seed=seed,
    )

    class_results = calculate_class_comparison(paired)

    differences = {
        metric: (
            performance["densenet121"][metric]
            - performance["resnet50"][metric]
        )
        for metric in METRIC_NAMES
    }

    if output_dir is None:
        run_id = datetime.now().strftime(
            "run_%Y%m%d_%H%M%S_%f"
        )

        output_dir = COMPARISON_ROOT / run_id

    output_dir = Path(output_dir).resolve()

    output_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    performance_table = pd.DataFrame([
        {"model": model_name, **values}
        for model_name, values in performance.items()
    ])

    performance_table.to_csv(
        output_dir / "model_comparison.csv",
        index=False,
    )

    class_results.to_csv(
        output_dir / "class_comparison.csv",
        index=False,
    )

    paired.to_csv(
        output_dir / "paired_predictions.csv",
        index=False,
    )

    paired[
        ~paired["prediction_agreement"]
    ].to_csv(
        output_dir / "disagreements.csv",
        index=False,
    )

    summary = {
        "evaluation_run": evaluation_run,
        "prediction_files": {
            name: str(path.resolve())
            for name, path in prediction_files.items()
        },
        "output_directory": str(output_dir),
        "performance": performance,
        "differences_densenet121_minus_resnet50": differences,
        "agreement": agreement,
        "mcnemar_test": statistical_test,
        "accuracy_difference_ci": confidence_interval,
        "limitations": [
            "Results apply to the selected test dataset.",
            "Statistical analysis uses images as sampling units.",
            "Patient-level independence has not been established.",
            "Prediction agreement does not establish clinical reliability.",
        ],
    }

    with (
        output_dir / "comparison_summary.json"
    ).open("w", encoding="utf-8") as file:
        json.dump(
            summary,
            file,
            indent=4,
            allow_nan=False,
        )

    save_performance_chart(
        performance,
        output_dir / "performance_comparison.png",
    )

    save_agreement_chart(
        agreement,
        output_dir / "prediction_agreement.png",
    )

    save_class_comparison_chart(
        class_results,
        output_dir / "class_f1_comparison.png",
    )

    print("\nMODEL COMPARISON RESULTS")
    print("=" * 65)

    print("Evaluation run:", evaluation_run)
    print("Matched test images:", len(paired))

    print(
        f"\n{'Metric':25s}"
        f"{'ResNet50':>15s}"
        f"{'DenseNet121':>15s}"
    )

    for metric in METRIC_NAMES:
        print(
            f"{metric:25s}"
            f"{performance['resnet50'][metric]:15.4f}"
            f"{performance['densenet121'][metric]:15.4f}"
        )

    print("\nPREDICTION AGREEMENT")
    print("-" * 65)

    print("Both correct:", agreement["both_correct"])

    print(
        "ResNet50 only correct:",
        agreement["resnet50_only_correct"],
    )

    print(
        "DenseNet121 only correct:",
        agreement["densenet121_only_correct"],
    )

    print("Both incorrect:", agreement["both_incorrect"])

    print(
        f"Agreement rate: "
        f"{agreement['agreement_rate']:.2%}"
    )

    print(
        f"Disagreement rate: "
        f"{agreement['disagreement_rate']:.2%}"
    )

    print("Cohen's kappa:", agreement["cohens_kappa"])

    print("\nSTATISTICAL COMPARISON")
    print("-" * 65)

    print(
        f"Accuracy difference: "
        f"{confidence_interval['difference'] * 100:+.2f} "
        "percentage points"
    )

    print(
        f"95% bootstrap CI: "
        f"[{confidence_interval['ci_lower'] * 100:.2f}, "
        f"{confidence_interval['ci_upper'] * 100:.2f}] pp"
    )

    print(
        f"McNemar p-value: "
        f"{statistical_test['p_value']:.6f}"
    )

    print(
        "Statistically significant:",
        statistical_test["statistically_significant"],
    )

    print(statistical_test["interpretation"])

    print("\nOutput directory:", output_dir)
    print("MODEL COMPARISON COMPLETED")

    return summary


def main():
    parser = argparse.ArgumentParser(
        description="Compare trained chest X-ray models."
    )

    parser.add_argument(
        "--evaluation-run",
        default=None,
    )

    parser.add_argument(
        "--expected-samples",
        type=int,
        default=EXPECTED_TEST_SAMPLES,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    args = parser.parse_args()

    compare_models(
        evaluation_run=args.evaluation_run,
        expected_samples=args.expected_samples,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
