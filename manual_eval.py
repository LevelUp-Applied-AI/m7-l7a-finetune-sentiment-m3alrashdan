"""
Stretch Tuesday — Manual Evaluation Harness.

Implement these without using Trainer.predict, sklearn metrics helpers, or
Hugging Face evaluate. The goal is to make the math explicit.
"""

import numpy as np
import torch


def manual_predict(model, tokenizer, texts: list[str], batch_size: int = 8):
    """
    Run manual PyTorch inference over a list of texts.

    Returns (preds, probs):
      preds: shape (N,), int class indices
      probs: shape (N, num_classes), probabilities (post-softmax)
    """
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")

    model.eval()
    device = next(model.parameters()).device
    all_preds = []
    all_probs = []

    for start in range(0, len(texts), batch_size):
        batch_texts = texts[start:start + batch_size]
        encoded = tokenizer(
            batch_texts,
            truncation=True,
            max_length=128,
            padding=True,
            return_tensors="pt",
        )
        encoded = {key: value.to(device) for key, value in encoded.items()}

        with torch.no_grad():
            outputs = model(**encoded)
            batch_probs = torch.softmax(outputs.logits, dim=-1)
            batch_preds = torch.argmax(batch_probs, dim=-1)

        all_probs.append(batch_probs.cpu().numpy())
        all_preds.append(batch_preds.cpu().numpy())

    if not all_preds:
        num_labels = getattr(model.config, "num_labels", 0)
        return np.array([], dtype=int), np.empty((0, num_labels), dtype=float)

    return np.concatenate(all_preds), np.concatenate(all_probs)


def compute_classification_report_from_arrays(y_true, y_pred) -> dict:
    """
    Compute accuracy, per-class precision/recall/F1, and macro-F1 from numpy
    primitives only — no sklearn, no Hugging Face evaluate.

    Returns:
      {
        "accuracy": float,
        "macro_f1": float,
        "per_class": {label_index: {"precision": ..., "recall": ..., "f1": ...}, ...},
      }
    """
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)

    if y_true.shape != y_pred.shape:
        raise ValueError("y_true and y_pred must have the same shape")
    if y_true.ndim != 1:
        raise ValueError("y_true and y_pred must be one-dimensional arrays")
    if len(y_true) == 0:
        return {"accuracy": 0.0, "macro_f1": 0.0, "per_class": {}}

    per_class = {}
    f1_scores = []

    for label in np.union1d(y_true, y_pred):
        label = int(label)
        true_is_label = y_true == label
        pred_is_label = y_pred == label

        true_positive = np.sum(true_is_label & pred_is_label)
        false_positive = np.sum(~true_is_label & pred_is_label)
        false_negative = np.sum(true_is_label & ~pred_is_label)

        precision_den = true_positive + false_positive
        recall_den = true_positive + false_negative
        precision = true_positive / precision_den if precision_den else 0.0
        recall = true_positive / recall_den if recall_den else 0.0
        f1_den = precision + recall
        f1 = (2 * precision * recall / f1_den) if f1_den else 0.0

        per_class[label] = {
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
        }
        f1_scores.append(f1)

    accuracy = np.sum(y_true == y_pred) / len(y_true)
    macro_f1 = np.mean(f1_scores)

    return {
        "accuracy": float(accuracy),
        "macro_f1": float(macro_f1),
        "per_class": per_class,
    }
