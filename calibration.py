"""
Stretch Tuesday — Calibration Analysis.

Reliability diagram + Expected Calibration Error (ECE).
"""

import numpy as np


def reliability_diagram(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 10):
    """
    Bin predictions by max predicted probability; compute empirical accuracy per bin.

    Returns (bucket_centers, bucket_accuracies, bucket_counts), all length n_bins.
    """
    probs = np.asarray(probs, dtype=float)
    y_true = np.asarray(y_true, dtype=int)
    _validate_calibration_inputs(probs, y_true, n_bins)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bucket_centers = (edges[:-1] + edges[1:]) / 2
    bucket_accuracies = np.zeros(n_bins, dtype=float)
    bucket_counts = np.zeros(n_bins, dtype=int)

    if len(y_true) == 0:
        return bucket_centers, bucket_accuracies, bucket_counts

    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)

    for bucket_idx in range(n_bins):
        left = edges[bucket_idx]
        right = edges[bucket_idx + 1]
        if bucket_idx == n_bins - 1:
            in_bucket = (confidences >= left) & (confidences <= right)
        else:
            in_bucket = (confidences >= left) & (confidences < right)

        bucket_counts[bucket_idx] = int(np.sum(in_bucket))
        if bucket_counts[bucket_idx] > 0:
            bucket_accuracies[bucket_idx] = np.mean(predictions[in_bucket] == y_true[in_bucket])

    return bucket_centers, bucket_accuracies, bucket_counts


def expected_calibration_error(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 10) -> float:
    """
    ECE = sum over bins of (bucket_count / N) * |bucket_accuracy - bucket_confidence|.

    A perfectly calibrated model has ECE = 0.
    """
    probs = np.asarray(probs, dtype=float)
    y_true = np.asarray(y_true, dtype=int)
    _validate_calibration_inputs(probs, y_true, n_bins)

    if len(y_true) == 0:
        return 0.0

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    ece = 0.0

    for bucket_idx in range(n_bins):
        left = edges[bucket_idx]
        right = edges[bucket_idx + 1]
        if bucket_idx == n_bins - 1:
            in_bucket = (confidences >= left) & (confidences <= right)
        else:
            in_bucket = (confidences >= left) & (confidences < right)

        bucket_count = np.sum(in_bucket)
        if bucket_count == 0:
            continue

        bucket_accuracy = np.mean(predictions[in_bucket] == y_true[in_bucket])
        bucket_confidence = np.mean(confidences[in_bucket])
        ece += (bucket_count / len(y_true)) * abs(bucket_accuracy - bucket_confidence)

    return float(ece)


def _validate_calibration_inputs(probs: np.ndarray, y_true: np.ndarray, n_bins: int) -> None:
    if n_bins <= 0:
        raise ValueError("n_bins must be positive")
    if probs.ndim != 2:
        raise ValueError("probs must be a two-dimensional array")
    if y_true.ndim != 1:
        raise ValueError("y_true must be a one-dimensional array")
    if probs.shape[0] != y_true.shape[0]:
        raise ValueError("probs and y_true must contain the same number of rows")


def plot_reliability(centers: np.ndarray, accs: np.ndarray, counts: np.ndarray, output_path: str) -> None:
    """Save a reliability diagram. Provided helper — do not modify."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 5))
    width = 1.0 / max(len(centers), 1)
    ax.bar(centers, accs, width=width * 0.9, edgecolor="black", alpha=0.8, label="Empirical accuracy")
    ax.plot([0, 1], [0, 1], "--", color="grey", label="Perfect calibration")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Predicted probability (bucket center)")
    ax.set_ylabel("Empirical accuracy")
    ax.set_title("Reliability diagram")
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
