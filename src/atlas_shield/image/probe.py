"""The trainable part of the image detector: a linear probe.

A linear probe is a logistic regression on top of frozen features. It has one
weight per feature dimension (768 for CLIP ViT-L/14) plus a bias, so it trains
in seconds on a CPU and cannot memorise much. That is a feature, not a bug:
with fewer knobs, it is forced to rely on what CLIP already knows, which is why
it generalizes better to unseen generators.

Later steps compare this with LoRA fine-tuning (more trainable parameters).
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression


def train_probe(features: np.ndarray, labels: np.ndarray, C: float = 1.0, seed: int = 0):
    """C controls regularisation: smaller C = simpler model (less overfitting)."""
    model = LogisticRegression(C=C, max_iter=5000, class_weight="balanced", random_state=seed)
    model.fit(features, labels)
    return model


def fake_probability(model, features: np.ndarray) -> np.ndarray:
    """Probability that each row is FAKE (column for class 1)."""
    return model.predict_proba(features)[:, list(model.classes_).index(1)]


def save_probe(model, path: str | Path, info: dict | None = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "info": info or {}}, path)


def load_probe(path: str | Path):
    bundle = joblib.load(path)
    return bundle["model"], bundle.get("info", {})
