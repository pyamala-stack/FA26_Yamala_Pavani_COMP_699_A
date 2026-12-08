
"""Classification metrics for chest X-ray model evaluation."""

import json
from pathlib import Path

import numpy as np

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
)

from src.config import CLASS_NAMES, NUM_CLASSES


def validate_inputs(y_true, y_pred, y_prob=None):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    if y_true.ndim != 1 or y_pred.ndim != 1:
        raise ValueError(
            "True and predicted labels must be one-dimensional."
        )

    if len(y_true) == 0:
        raise ValueError("Evaluation labels cannot be empty.")

    if len(y_true) != len(y_pred):
        raise ValueError(
            "True and predicted labels must have equal lengths."
        )

    valid_labels = np.arange(NUM_CLASSES)

    if not np.all(np.isin(y_true, valid_labels)):
        raise ValueError("Invalid values in true labels.")

    if not np.all(np.isin(y_pred, valid_labels)):
        raise ValueError("Invalid values in predicted labels.")

    y_true = y_true.astype(int)
    y_pred = y_pred.astype(int)

    if y_prob is not None:
        y_prob = np.asarray(y_prob, dtype=np.float64)

        expected_shape = (len(y_true), NUM_CLASSES)

        if y_prob.shape != expected_shape:
            raise ValueError(
                f"Expected probability shape {expected_shape}, "
                f"received {y_prob.shape}."
            )

        if not np.all(np.isfinite(y_prob)):
            raise ValueError(
                "Probabilities contain NaN or infinite values."
            )

        if np.any(y_prob < 0) or np.any(y_prob > 1):
            raise ValueError(
                "Probabilities must be between 0 and 1."
            )

        if not np.allclose(
            y_prob.sum(axis=1),
            1.0,
            atol=1e-5,
            rtol=0,
        ):
            raise ValueError(
                "Class probabilities must sum to 1."
            )

        predicted_labels = np.argmax(y_prob, axis=1)

        if not np.array_equal(y_pred, predicted_labels):
            raise ValueError(
                "Predicted labels do not match probability argmax."
            )

    return y_true, y_pred, y_prob


def safe_divide(numerator, denominator):
    if denominator == 0:
        return None

    return float(numerator / denominator)


def calculate_confusion_matrix(y_true, y_pred):
    y_true, y_pred, _ = validate_inputs(y_true, y_pred)

    return confusion_matrix(
        y_true,
        y_pred,
        labels=list(range(NUM_CLASSES)),
    )


def calculate_class_metrics(y_true, y_pred):
    y_true, y_pred, _ = validate_inputs(y_true, y_pred)

    matrix = calculate_confusion_matrix(y_true, y_pred)
    total_samples = matrix.sum()

    results = {}

    for index, class_name in enumerate(CLASS_NAMES):
        tp = int(matrix[index, index])
        fp = int(matrix[:, index].sum() - tp)
        fn = int(matrix[index, :].sum() - tp)
        tn = int(total_samples - tp - fp - fn)

        precision = safe_divide(tp, tp + fp)
        recall = safe_divide(tp, tp + fn)
        specificity = safe_divide(tn, tn + fp)
        f1 = safe_divide(2 * tp, 2 * tp + fp + fn)

        results[class_name] = {
            "class_index": index,
            "precision": precision,
            "recall": recall,
            "sensitivity": recall,
            "specificity": specificity,
            "f1_score": f1,
            "support": tp + fn,
            "predicted_count": tp + fp,
            "true_positives": tp,
            "true_negatives": tn,
            "false_positives": fp,
            "false_negatives": fn,
        }

    return results


def calculate_roc_auc(y_true, y_prob):
    y_prob = np.asarray(y_prob, dtype=np.float64)

    if y_prob.ndim != 2 or y_prob.shape[1] != NUM_CLASSES:
        raise ValueError(
            f"Probabilities must have {NUM_CLASSES} columns."
        )

    y_pred = np.argmax(y_prob, axis=1)

    y_true, _, y_prob = validate_inputs(
        y_true,
        y_pred,
        y_prob,
    )

    results = {
        "macro_ovr": None,
        "weighted_ovr": None,
        "per_class": {},
        "warnings": [],
    }

    for index, class_name in enumerate(CLASS_NAMES):
        binary_labels = (y_true == index).astype(int)

        if len(np.unique(binary_labels)) < 2:
            results["per_class"][class_name] = None

            results["warnings"].append(
                f"ROC-AUC is undefined for {class_name}: "
                "both positive and negative samples are required."
            )

            continue

        results["per_class"][class_name] = float(
            roc_auc_score(
                binary_labels,
                y_prob[:, index],
            )
        )

    if len(np.unique(y_true)) == NUM_CLASSES:
        results["macro_ovr"] = float(
            roc_auc_score(
                y_true,
                y_prob,
                labels=list(range(NUM_CLASSES)),
                multi_class="ovr",
                average="macro",
            )
        )

        results["weighted_ovr"] = float(
            roc_auc_score(
                y_true,
                y_prob,
                labels=list(range(NUM_CLASSES)),
                multi_class="ovr",
                average="weighted",
            )
        )

    else:
        results["warnings"].append(
            "Multiclass ROC-AUC requires all configured classes."
        )

    return results


def calculate_metrics(y_true, y_pred, y_prob=None):
    y_true, y_pred, y_prob = validate_inputs(
        y_true,
        y_pred,
        y_prob,
    )

    labels = list(range(NUM_CLASSES))

    matrix = calculate_confusion_matrix(
        y_true,
        y_pred,
    )

    class_metrics = calculate_class_metrics(
        y_true,
        y_pred,
    )

    warnings = []

    missing_classes = [
        CLASS_NAMES[index]
        for index in labels
        if not np.any(y_true == index)
    ]

    if missing_classes:
        warnings.append(
            "Classes missing from true labels: "
            + ", ".join(missing_classes)
        )

        warnings.append(
            "Balanced accuracy averages recall over observed "
            "classes only. Macro metrics use all configured classes."
        )

    undefined_metrics = []

    for class_name, values in class_metrics.items():
        for metric_name in (
            "precision",
            "recall",
            "specificity",
            "f1_score",
        ):
            if values[metric_name] is None:
                undefined_metrics.append(
                    f"{class_name}: {metric_name}"
                )

    if undefined_metrics:
        warnings.append(
            "Undefined class-wise metrics: "
            + "; ".join(undefined_metrics)
            + ". Undefined precision, recall and F1 values "
            "are treated as zero in aggregate sklearn metrics."
        )

    results = {
        "total_samples": int(len(y_true)),
        "correct_predictions": int(
            np.sum(y_true == y_pred)
        ),
        "incorrect_predictions": int(
            np.sum(y_true != y_pred)
        ),
        "class_names": list(CLASS_NAMES),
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
        "weighted_precision": float(
            precision_score(
                y_true,
                y_pred,
                labels=labels,
                average="weighted",
                zero_division=0,
            )
        ),
        "weighted_recall": float(
            recall_score(
                y_true,
                y_pred,
                labels=labels,
                average="weighted",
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
        "confusion_matrix": matrix.tolist(),
        "class_metrics": class_metrics,
        "classification_report": classification_report(
            y_true,
            y_pred,
            labels=labels,
            target_names=CLASS_NAMES,
            output_dict=True,
            zero_division=0,
        ),
        "roc_auc": None,
        "warnings": warnings,
    }

    if y_prob is not None:
        results["roc_auc"] = calculate_roc_auc(
            y_true,
            y_prob,
        )

        results["warnings"].extend(
            results["roc_auc"]["warnings"]
        )

    else:
        results["warnings"].append(
            "ROC-AUC was not calculated because "
            "class probabilities were not provided."
        )

    return results


def format_metric(value):
    if value is None:
        return "N/A"

    return f"{value:.4f}"


def print_metrics(metrics, model_name=None):
    print("\n" + "=" * 70)
    print("CLASSIFICATION EVALUATION SUMMARY")

    if model_name is not None:
        print(f"Model: {model_name}")

    print("=" * 70)

    print(
        f"Total samples:         "
        f"{metrics['total_samples']}"
    )

    print(
        f"Correct predictions:   "
        f"{metrics['correct_predictions']}"
    )

    print(
        f"Incorrect predictions: "
        f"{metrics['incorrect_predictions']}"
    )

    print("\nOVERALL METRICS")
    print("-" * 70)

    metric_names = {
        "accuracy": "Accuracy",
        "balanced_accuracy": "Balanced accuracy",
        "macro_precision": "Macro precision",
        "macro_recall": "Macro recall",
        "macro_f1": "Macro F1-score",
        "weighted_precision": "Weighted precision",
        "weighted_recall": "Weighted recall",
        "weighted_f1": "Weighted F1-score",
    }

    for key, name in metric_names.items():
        print(
            f"{name:25s}: "
            f"{format_metric(metrics[key])}"
        )

    print("\nCLASS-WISE METRICS")
    print("-" * 85)

    print(
        f"{'Class':18s}"
        f"{'Precision':>11s}"
        f"{'Recall':>11s}"
        f"{'F1-score':>11s}"
        f"{'Specificity':>13s}"
        f"{'Support':>10s}"
    )

    for class_name, values in metrics["class_metrics"].items():
        print(
            f"{class_name:18s}"
            f"{format_metric(values['precision']):>11s}"
            f"{format_metric(values['recall']):>11s}"
            f"{format_metric(values['f1_score']):>11s}"
            f"{format_metric(values['specificity']):>13s}"
            f"{values['support']:>10d}"
        )

    print("\nCONFUSION MATRIX")
    print("-" * 70)
    print("Rows: True labels")
    print("Columns: Predicted labels")
    print("Class order:", metrics["class_names"])

    print(
        np.asarray(metrics["confusion_matrix"])
    )

    if metrics["roc_auc"] is not None:
        auc = metrics["roc_auc"]

        print("\nROC-AUC (ONE-VS-REST)")
        print("-" * 70)

        print(
            "Macro ROC-AUC:    "
            + format_metric(auc["macro_ovr"])
        )

        print(
            "Weighted ROC-AUC: "
            + format_metric(auc["weighted_ovr"])
        )

        for class_name, value in auc["per_class"].items():
            print(
                f"{class_name:18s}: "
                f"{format_metric(value)}"
            )

    if metrics["warnings"]:
        print("\nWARNINGS")
        print("-" * 70)

        for warning in metrics["warnings"]:
            print(f"- {warning}")

    print("=" * 70)


def save_metrics(metrics, output_path):
    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with output_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            metrics,
            file,
            indent=4,
            allow_nan=False,
        )

    return output_path
