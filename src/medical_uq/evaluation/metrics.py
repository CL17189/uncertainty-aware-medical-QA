from __future__ import annotations

import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score


def expected_calibration_error(
    confidences: list[float],
    correctness: list[int],
    n_bins: int = 10,
) -> float:
    conf = np.asarray(confidences)
    corr = np.asarray(correctness)
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for lower, upper in zip(bin_edges[:-1], bin_edges[1:], strict=True):
        mask = (conf >= lower) & (conf < upper if upper < 1.0 else conf <= upper)
        if not np.any(mask):
            continue
        bin_acc = corr[mask].mean()
        bin_conf = conf[mask].mean()
        ece += abs(bin_acc - bin_conf) * mask.mean()
    return float(ece)


def multiclass_brier_score(
    probabilities: list[list[float]],
    gold_indices: list[int],
) -> float:
    prob_array = np.asarray(probabilities)
    target = np.zeros_like(prob_array)
    for row_index, gold_index in enumerate(gold_indices):
        target[row_index, gold_index] = 1.0
    return float(np.mean(np.sum((prob_array - target) ** 2, axis=1)))


def compute_reliability_metrics(
    probabilities: list[list[float]],
    gold_indices: list[int],
    predicted_indices: list[int],
) -> dict[str, float]:
    prob_array = np.asarray(probabilities)
    row_sums = prob_array.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0.0] = 1.0
    prob_array = prob_array / row_sums
    confidence = prob_array.max(axis=1)
    correctness = (np.asarray(predicted_indices) == np.asarray(gold_indices)).astype(int)
    error_labels = 1 - correctness

    metrics = {
        "accuracy": float(correctness.mean()),
        "ece": expected_calibration_error(confidence.tolist(), correctness.tolist()),
        "brier_score": multiclass_brier_score(probabilities, gold_indices),
        "nll": float(log_loss(gold_indices, prob_array, labels=list(range(prob_array.shape[1])))),
    }

    if len(np.unique(error_labels)) > 1:
        error_score = 1.0 - confidence
        metrics["error_auroc"] = float(roc_auc_score(error_labels, error_score))
        metrics["error_auprc"] = float(average_precision_score(error_labels, error_score))
    else:
        metrics["error_auroc"] = math.nan
        metrics["error_auprc"] = math.nan

    return metrics


def compute_error_detection_metrics(
    error_labels: list[int],
    uncertainty_scores: list[float],
    prefix: str,
) -> dict[str, float]:
    error_array = np.asarray(error_labels)
    score_array = np.asarray(uncertainty_scores)
    metrics: dict[str, float] = {}

    if len(error_array) == 0 or len(np.unique(error_array)) <= 1:
        metrics[f"{prefix}_error_auroc"] = math.nan
        metrics[f"{prefix}_error_auprc"] = math.nan
        return metrics

    metrics[f"{prefix}_error_auroc"] = float(roc_auc_score(error_array, score_array))
    metrics[f"{prefix}_error_auprc"] = float(average_precision_score(error_array, score_array))
    return metrics


def plot_reliability_diagram(
    confidences: list[float],
    correctness: list[int],
    output_path: str | Path,
    n_bins: int = 10,
) -> None:
    conf = np.asarray(confidences)
    corr = np.asarray(correctness)
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)

    xs = []
    ys = []
    for lower, upper in zip(bin_edges[:-1], bin_edges[1:], strict=True):
        mask = (conf >= lower) & (conf < upper if upper < 1.0 else conf <= upper)
        if not np.any(mask):
            continue
        xs.append(conf[mask].mean())
        ys.append(corr[mask].mean())

    plt.figure(figsize=(5, 5))
    plt.plot([0, 1], [0, 1], linestyle="--", label="Perfect calibration")
    plt.scatter(xs, ys, color="#1f77b4")
    plt.plot(xs, ys, color="#1f77b4")
    plt.xlabel("Confidence")
    plt.ylabel("Accuracy")
    plt.title("Reliability Diagram")
    plt.legend()
    plt.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=200)
    plt.close()
