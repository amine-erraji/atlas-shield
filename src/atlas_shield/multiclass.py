"""Three answers instead of two: REAL / AI-EDITED / AI-GENERATED (experiment E10).

Why: the binary detector only ever saw untouched real photos, so it called ordinary
edited photos (filters, crops, captions) "AI", and it could not tell a real photo that
an AI tool partly changed from an image made entirely by AI.

Classes:
    0 real          real photos, INCLUDING ordinary edits (training adds edited copies
                    made by atlas_shield.data.augment.photo_edit with the label kept)
    1 ai_edited     real photos changed by an AI editing model (folder fake/aiedit_<model>/)
    2 ai_generated  images made entirely by an AI generator (any other fake/<generator>/)

The folder name decides the class, so the existing folder layout and feature files work unchanged.
"""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression

from atlas_shield.data.folders import REAL

CLASSES = ("real", "ai_edited", "ai_generated")
AIEDIT_PREFIX = "aiedit_"


def labels3(sources) -> np.ndarray:
    sources = np.asarray(sources).astype(str)
    y = np.full(len(sources), 2, dtype=int)
    y[sources == REAL] = 0
    y[np.char.startswith(sources, AIEDIT_PREFIX)] = 1
    return y


def subset(data: dict, idx) -> dict:
    return {k: data[k][idx] for k in ("features", "sources", "paths")}


def concat(*parts: dict) -> dict:
    parts = [p for p in parts if p is not None]
    return {k: np.concatenate([p[k] for p in parts]) for k in ("features", "sources", "paths")}


def with_extra(train: dict, extra: dict | None) -> dict:
    """Add edited/degraded copies, but only of images that are in `train` (no leakage)."""
    if extra is None:
        return train
    return concat(train, subset(extra, np.flatnonzero(np.isin(extra["paths"], train["paths"]))))


def split_edit_dataset(data: dict, fraction: float = 0.7, seed: int = 0):
    """Split an AI-edit dataset BY EDIT MODEL: `fraction` of the edit models go to training,
    the rest are only used for testing. Its real originals are split in the same ratio.
    """
    src = np.asarray(data["sources"]).astype(str)
    models = sorted({s for s in src if s.startswith(AIEDIT_PREFIX)})
    if len(models) < 2:
        raise ValueError("Need at least 2 AI-edit models to split them.")
    rng = np.random.default_rng(seed)
    order = [str(m) for m in rng.permutation(models)]
    n_train = min(len(models) - 1, max(1, int(round(len(models) * fraction))))
    train_models, test_models = sorted(order[:n_train]), sorted(order[n_train:])
    real_idx = np.flatnonzero(src == REAL)
    rng.shuffle(real_idx)
    cut = int(round(len(real_idx) * fraction))
    train_idx = np.concatenate([real_idx[:cut], np.flatnonzero(np.isin(src, train_models))])
    test_idx = np.concatenate([real_idx[cut:], np.flatnonzero(np.isin(src, test_models))])
    return subset(data, np.sort(train_idx)), subset(data, np.sort(test_idx)), train_models, test_models


def train3(data: dict, C: float = 1.0, seed: int = 0) -> LogisticRegression:
    model = LogisticRegression(C=C, max_iter=3000, class_weight="balanced", random_state=seed)
    model.fit(data["features"], labels3(data["sources"]))
    return model


def predict3(model, features) -> np.ndarray:
    """Predicted class index (0 real, 1 ai_edited, 2 ai_generated)."""
    return model.classes_[np.argmax(model.predict_proba(features), axis=1)]


def group_row(name: str, model, data: dict, mask=None) -> dict:
    """Share of images in a group that got each of the three answers."""
    feats = data["features"] if mask is None else data["features"][mask]
    n = len(feats)
    row = {"group": name, "n": int(n)}
    if n == 0:
        return row | {c: None for c in CLASSES}
    pred = predict3(model, feats)
    for i, c in enumerate(CLASSES):
        row[c] = round(float(np.mean(pred == i)), 4)
    return row


def evaluate(model, tests: dict[str, dict]) -> list[dict]:
    """tests: name -> feature dict. Each test set is reported per true class (and per AI-edit model)."""
    rows = []
    for name, data in tests.items():
        y = labels3(data["sources"])
        for k, c in enumerate(CLASSES):
            if np.any(y == k):
                rows.append(group_row(f"{name}: true {c}", model, data, y == k))
        src = np.asarray(data["sources"]).astype(str)
        for m in sorted({s for s in src if s.startswith(AIEDIT_PREFIX)}):
            rows.append(group_row(f"{name}: {m}", model, data, src == m))
    return rows


def to_markdown(rows: list[dict]) -> str:
    cols = ["group", "n", *CLASSES]
    lines = ["| group | n | → REAL | → AI-EDITED | → AI-GENERATED |", "|---|---|---|---|---|"]
    for r in rows:
        lines.append("| " + " | ".join("" if r[c] is None else str(r[c]) for c in cols) + " |")
    return "\n".join(lines)
