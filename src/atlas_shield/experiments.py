"""Experiments on cached features. No GPU needed: everything here runs on CPU.

Two experiments:
- random:        normal train/test split. Tells you if the pipeline works (E1).
- leave_one_out: for each generator G, train without G and test on G (E2).
                 Tells you if the detector catches fakes from UNSEEN tools.

Optional extras:
- extra_train:   features of DEGRADED copies of the same images (robustness
                 training). Only rows whose image is in the training split are
                 used, so a test image never leaks into training.
- test_override: features of degraded copies, used instead of the clean test
                 features (robustness test, E6).
"""

from __future__ import annotations

import numpy as np

from atlas_shield.data.folders import generators, labels_from_sources, split_leave_one_out, split_random
from atlas_shield.eval.metrics import summary
from atlas_shield.image.probe import fake_probability, train_probe


def _rows_for_paths(data: dict, wanted_paths: np.ndarray) -> np.ndarray:
    """Indices of rows in `data` whose path is in wanted_paths, in wanted order."""
    index = {p: i for i, p in enumerate(data["paths"])}
    missing = [p for p in wanted_paths if p not in index]
    if missing:
        raise ValueError(
            f"{len(missing)} test images are missing from the override features "
            f"(e.g. {missing[0]}). Extract both files from the same data folder."
        )
    return np.array([index[p] for p in wanted_paths])


def run_split(
    data: dict,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    extra_train: dict | None = None,
    test_override: dict | None = None,
    C: float = 1.0,
    seed: int = 0,
):
    X, sources, paths = data["features"], data["sources"], data["paths"]
    y = labels_from_sources(sources)

    X_train, y_train = X[train_idx], y[train_idx]
    if extra_train is not None:
        train_paths = set(paths[train_idx].tolist())
        keep = np.array([p in train_paths for p in extra_train["paths"]])
        X_train = np.concatenate([X_train, extra_train["features"][keep]])
        y_train = np.concatenate([y_train, labels_from_sources(extra_train["sources"][keep])])

    model = train_probe(X_train, y_train, C=C, seed=seed)

    if test_override is None:
        X_test, y_test = X[test_idx], y[test_idx]
    else:
        rows = _rows_for_paths(test_override, paths[test_idx])
        X_test = test_override["features"][rows]
        y_test = labels_from_sources(test_override["sources"][rows])

    scores = fake_probability(model, X_test)
    metrics = summary(y_test, scores)
    metrics["n_train"] = int(len(y_train))
    return model, metrics


def run_random(data: dict, test_fraction=0.2, seed=0, **kw) -> dict:
    train_idx, test_idx = split_random(data["sources"], test_fraction, seed)
    _, metrics = run_split(data, train_idx, test_idx, seed=seed, **kw)
    return {"mode": "random", "rows": [{"held_out": "-", **metrics}]}


def run_leave_one_out(data: dict, test_fraction=0.2, seed=0, **kw) -> dict:
    rows = []
    for gen in generators(data["sources"]):
        train_idx, test_idx = split_leave_one_out(data["sources"], gen, test_fraction, seed)
        _, metrics = run_split(data, train_idx, test_idx, seed=seed, **kw)
        rows.append({"held_out": gen, **metrics})
    mean = {k: round(float(np.mean([r[k] for r in rows])), 4) for k in ("auc", "accuracy@0.5", "eer", "ece")}
    return {"mode": "leave_one_out", "rows": rows, "mean": mean}


def to_markdown(results: dict) -> str:
    cols = ["held_out", "n", "n_fake", "n_train", "auc", "accuracy@0.5", "eer", "ece"]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in results["rows"]:
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    if "mean" in results:
        m = results["mean"]
        lines.append(f"| **mean** | | | | {m['auc']} | {m['accuracy@0.5']} | {m['eer']} | {m['ece']} |")
    return "\n".join(lines)
