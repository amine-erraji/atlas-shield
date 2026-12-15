"""Cross-dataset experiments: does a detector trained on one dataset work on another?

E7 (mode "cross"):
    Train on dataset A (e.g. GenImage, older generators), test on dataset B
    (e.g. OpenFake, modern generators), one row per generator of B.
    This is the honest test for "will it work on today's AI tools?".

E8 (mode "mixed"):
    Split the generators of B into two groups. Add group 1 (and half of B's real
    images) to training, test on group 2 (and the other half of B's reals).
    Compare with the model trained on A only, on exactly the same test images.
    This answers "does training on SOME modern generators help on OTHER ones?".

Threshold calibration:
    A model's 0.5 cut-off is often wrong on new data (E2 showed fakes from unseen
    generators get low scores). So we also report accuracy at a threshold chosen
    on a held-out calibration slice of the TRAINING data (the EER threshold).
    The test set is never used to pick the threshold.
"""

from __future__ import annotations

import numpy as np

from atlas_shield.data.folders import REAL, generators, labels_from_sources, split_random
from atlas_shield.eval.metrics import accuracy, summary
from atlas_shield.image.probe import fake_probability, train_probe


def _subset(data: dict, idx: np.ndarray) -> dict:
    return {k: v[idx] for k, v in data.items()}


def _concat(*parts: dict) -> dict:
    return {k: np.concatenate([p[k] for p in parts]) for k in ("features", "sources", "paths")}


def _with_extra(train: dict, extra: dict | None) -> dict:
    """Add degraded copies, but only of images that are in `train` (no leakage)."""
    if extra is None:
        return train
    keep = np.isin(extra["paths"], train["paths"])
    return _concat(train, _subset(extra, np.flatnonzero(keep)))


def fit_and_calibrate(train: dict, extra: dict | None = None, C: float = 1.0, seed: int = 0,
                      calib_fraction: float = 0.2):
    """Train on (1 - calib_fraction) of `train`, pick the EER threshold on the rest.

    Returns (model, threshold, n_train).
    """
    fit_idx, cal_idx = split_random(train["sources"], calib_fraction, seed)
    fit = _with_extra(_subset(train, fit_idx), extra)
    cal = _subset(train, cal_idx)
    model = train_probe(fit["features"], labels_from_sources(fit["sources"]), C=C, seed=seed)
    cal_scores = fake_probability(model, cal["features"])
    threshold = summary(labels_from_sources(cal["sources"]), cal_scores)["eer_threshold"]
    return model, float(threshold), int(len(fit["sources"]))


def per_generator(model, test: dict, threshold: float) -> list[dict]:
    """One row per generator in `test`: that generator's fakes against ALL real test images."""
    scores = fake_probability(model, test["features"])
    y = labels_from_sources(test["sources"])
    real = test["sources"] == REAL
    rows = []
    for gen in generators(test["sources"]):
        m = real | (test["sources"] == gen)
        row = {"held_out": gen, **summary(y[m], scores[m])}
        row["accuracy@cal"] = round(accuracy(y[m], scores[m], threshold), 4)
        rows.append(row)
    overall = {"held_out": "ALL", **summary(y, scores)}
    overall["accuracy@cal"] = round(accuracy(y, scores, threshold), 4)
    rows.append(overall)
    return rows


def _mean(rows: list[dict], keys) -> dict:
    gen_rows = [r for r in rows if r["held_out"] != "ALL"]
    return {k: round(float(np.mean([r[k] for r in gen_rows])), 4) for k in keys}


def run_cross(train: dict, test: dict, extra: dict | None = None, C: float = 1.0, seed: int = 0,
              calib_fraction: float = 0.2) -> dict:
    model, thr, n_train = fit_and_calibrate(train, extra, C, seed, calib_fraction)
    rows = per_generator(model, test, thr)
    for r in rows:
        r["n_train"] = n_train
    return {"mode": "cross", "threshold": round(thr, 4), "rows": rows,
            "mean": _mean(rows, ("auc", "accuracy@0.5", "accuracy@cal", "eer"))}


def split_generators(sources, fraction: float = 0.5, seed: int = 0) -> tuple[list[str], list[str]]:
    """Randomly put `fraction` of the generators into training, the rest into testing."""
    gens = generators(sources)
    if len(gens) < 2:
        raise ValueError("Need at least 2 generators to split them.")
    rng = np.random.default_rng(seed)
    order = [str(g) for g in rng.permutation(gens)]
    n_train = min(len(gens) - 1, max(1, int(round(len(gens) * fraction))))
    return sorted(order[:n_train]), sorted(order[n_train:])


def split_mixed(test: dict, fraction: float = 0.5, seed: int = 0):
    """Split dataset B into (part added to training, part kept for testing).

    Generators are split into two groups; real images are split in half.
    No image and no generator is in both parts.
    """
    train_gens, test_gens = split_generators(test["sources"], fraction, seed)
    rng = np.random.default_rng(seed + 1)
    real_idx = np.flatnonzero(test["sources"] == REAL)
    rng.shuffle(real_idx)
    half = len(real_idx) // 2
    add_idx = np.concatenate([real_idx[:half], np.flatnonzero(np.isin(test["sources"], train_gens))])
    keep_idx = np.concatenate([real_idx[half:], np.flatnonzero(np.isin(test["sources"], test_gens))])
    return _subset(test, np.sort(add_idx)), _subset(test, np.sort(keep_idx)), train_gens, test_gens


def run_mixed(train: dict, test: dict, extra: dict | None = None, C: float = 1.0, seed: int = 0,
              calib_fraction: float = 0.2, fraction: float = 0.5) -> dict:
    add, keep, train_gens, test_gens = split_mixed(test, fraction, seed)

    before, thr_b, n_b = fit_and_calibrate(train, extra, C, seed, calib_fraction)
    after, thr_a, n_a = fit_and_calibrate(_concat(train, add), extra, C, seed, calib_fraction)

    rows_b = {r["held_out"]: r for r in per_generator(before, keep, thr_b)}
    rows_a = {r["held_out"]: r for r in per_generator(after, keep, thr_a)}
    rows = []
    for gen in [*test_gens, "ALL"]:
        b, a = rows_b[gen], rows_a[gen]
        rows.append({
            "held_out": gen, "n": a["n"], "n_fake": a["n_fake"],
            "auc_before": b["auc"], "auc_after": a["auc"],
            "acc_cal_before": b["accuracy@cal"], "acc_cal_after": a["accuracy@cal"],
        })
    return {"mode": "mixed", "added_generators": train_gens, "tested_generators": test_gens,
            "threshold_before": round(thr_b, 4), "threshold_after": round(thr_a, 4),
            "n_train_before": n_b, "n_train_after": n_a, "rows": rows,
            "mean": _mean(rows, ("auc_before", "auc_after", "acc_cal_before", "acc_cal_after"))}


def to_markdown(results: dict) -> str:
    if results["mode"] == "cross":
        cols = ["held_out", "n", "n_fake", "auc", "accuracy@0.5", "accuracy@cal", "eer"]
    else:
        cols = ["held_out", "n", "n_fake", "auc_before", "auc_after", "acc_cal_before", "acc_cal_after"]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in results["rows"]:
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    m = results["mean"]
    lines.append("| **mean over generators** | | | " + " | ".join(str(m[c]) for c in cols[3:] if c in m) + " |")
    return "\n".join(lines)
