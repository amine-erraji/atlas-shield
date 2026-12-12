"""Evaluation metrics.

Convention: `scores` are the model's probability that a sample is FAKE (0..1),
`labels` are 0 = real, 1 = fake.

- AUC: how well the scores rank fakes above reals, at every threshold.
       0.5 = coin flip, 1.0 = perfect. Our headline metric.
- Accuracy: share of correct answers at one threshold (default 0.5).
- EER (equal error rate): the error at the threshold where "real called fake"
       and "fake called real" happen equally often. Standard for audio.
       Lower is better.
- ECE (expected calibration error): when the model says "80% sure", is it
       right about 80% of the time? Lower is better. Matters for the
       "not sure" feature.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve


def _check(labels, scores):
    labels = np.asarray(labels).astype(int)
    scores = np.asarray(scores, dtype=float)
    if labels.shape != scores.shape:
        raise ValueError(f"labels {labels.shape} and scores {scores.shape} differ")
    if len(np.unique(labels)) < 2:
        raise ValueError("Need both real (0) and fake (1) samples to compute this metric.")
    return labels, scores


def auc(labels, scores) -> float:
    labels, scores = _check(labels, scores)
    return float(roc_auc_score(labels, scores))


def accuracy(labels, scores, threshold: float = 0.5) -> float:
    labels = np.asarray(labels).astype(int)
    preds = (np.asarray(scores) >= threshold).astype(int)
    return float((preds == labels).mean())


def eer(labels, scores) -> tuple[float, float]:
    """Return (equal error rate, threshold where it happens)."""
    labels, scores = _check(labels, scores)
    fpr, tpr, thresholds = roc_curve(labels, scores)
    fnr = 1.0 - tpr
    i = int(np.nanargmin(np.abs(fnr - fpr)))
    return float((fpr[i] + fnr[i]) / 2.0), float(thresholds[i])


def ece(labels, probs, n_bins: int = 10) -> float:
    """Expected calibration error for a binary classifier."""
    labels = np.asarray(labels).astype(int)
    probs = np.asarray(probs, dtype=float)
    preds = (probs >= 0.5).astype(int)
    confidence = np.where(preds == 1, probs, 1.0 - probs)  # 0.5 .. 1.0
    correct = (preds == labels).astype(float)
    edges = np.linspace(0.5, 1.0, n_bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        in_bin = (confidence >= lo) & ((confidence < hi) if hi < 1.0 else (confidence <= hi))
        if in_bin.any():
            total += in_bin.mean() * abs(correct[in_bin].mean() - confidence[in_bin].mean())
    return float(total)


def summary(labels, scores) -> dict:
    e, thr = eer(labels, scores)
    return {
        "n": int(len(labels)),
        "n_fake": int(np.sum(labels)),
        "auc": round(auc(labels, scores), 4),
        "accuracy@0.5": round(accuracy(labels, scores), 4),
        "eer": round(e, 4),
        "eer_threshold": round(thr, 4),
        "ece": round(ece(labels, scores), 4),
    }
