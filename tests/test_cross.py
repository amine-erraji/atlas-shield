"""Tests for the cross-dataset experiments (E7, E8), with fake features (no GPU, no CLIP)."""

import numpy as np
import pytest

from atlas_shield.cross import run_cross, run_mixed, split_generators, split_mixed, to_markdown


@pytest.fixture
def other_dataset():
    """A second 'dataset' with its own generators, sharing the same fake direction."""
    rng = np.random.default_rng(7)
    sources, feats = [], []
    for src, n in [("real", 80), ("new_a", 40), ("new_b", 40), ("new_c", 40), ("new_d", 40)]:
        x = rng.normal(size=(n, 16))
        if src != "real":
            x[:, 0] += 2.5
        feats.append(x)
        sources += [src] * n
    return {"features": np.concatenate(feats).astype(np.float32), "sources": np.array(sources),
            "paths": np.array([f"other_{i}.png" for i in range(len(sources))])}


def test_cross_reports_every_test_generator(separable_features, other_dataset):
    res = run_cross(separable_features, other_dataset)
    assert [r["held_out"] for r in res["rows"]] == ["new_a", "new_b", "new_c", "new_d", "ALL"]
    assert 0.0 <= res["threshold"] <= 1.0
    assert res["mean"]["auc"] > 0.9  # shared fake direction transfers
    assert "mean over generators" in to_markdown(res)


def test_split_generators_is_disjoint_and_repeatable():
    sources = np.array(["real", "a", "b", "c", "d", "e"])
    tr, te = split_generators(sources, 0.5, seed=3)
    assert set(tr).isdisjoint(te) and set(tr) | set(te) == {"a", "b", "c", "d", "e"}
    assert (tr, te) == split_generators(sources, 0.5, seed=3)


def test_mixed_never_tests_on_training_images(other_dataset):
    add, keep, train_gens, test_gens = split_mixed(other_dataset, 0.5, seed=0)
    assert set(add["paths"]).isdisjoint(keep["paths"])
    assert set(np.unique(keep["sources"])) - {"real"} == set(test_gens)
    assert set(np.unique(add["sources"])) - {"real"} == set(train_gens)


def test_mixed_compares_before_and_after(separable_features, other_dataset):
    res = run_mixed(separable_features, other_dataset)
    assert res["n_train_after"] > res["n_train_before"]
    assert [r["held_out"] for r in res["rows"]] == [*res["tested_generators"], "ALL"]
    assert "auc_after" in to_markdown(res)
