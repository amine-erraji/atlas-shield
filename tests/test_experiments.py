"""Tests for the training/evaluation logic, using fake features (no GPU, no CLIP)."""

import numpy as np
import pytest

from atlas_shield.experiments import run_leave_one_out, run_random, run_split, to_markdown
from atlas_shield.image.features import extract, load_features, save_features
from atlas_shield.image.probe import fake_probability, load_probe, save_probe, train_probe


def test_random_split_learns_separable_data(separable_features):
    res = run_random(separable_features)
    assert res["rows"][0]["auc"] > 0.95


def test_leave_one_out_reports_every_generator(separable_features):
    res = run_leave_one_out(separable_features)
    assert [r["held_out"] for r in res["rows"]] == ["gen_a", "gen_b", "gen_c"]
    # the shared "fake direction" lets it catch the unseen generator
    assert res["mean"]["auc"] > 0.9
    assert "mean" in to_markdown(res)


def test_extra_train_only_uses_training_images(separable_features):
    """Augmented copies of TEST images must never reach training (data leakage)."""
    data = separable_features
    n = len(data["paths"])
    train_idx, test_idx = np.arange(0, n, 2), np.arange(1, n, 2)
    extra = {k: v.copy() for k, v in data.items()}
    _, with_extra = run_split(data, train_idx, test_idx, extra_train=extra)
    assert with_extra["n_train"] == 2 * len(train_idx)


def test_test_override_needs_matching_paths(separable_features):
    data = separable_features
    bad = {k: v.copy() for k, v in data.items()}
    bad["paths"] = np.array([f"other_{i}.png" for i in range(len(bad["paths"]))])
    with pytest.raises(ValueError):
        run_split(data, np.arange(0, 200), np.arange(200, 300), test_override=bad)


def test_probe_save_load_roundtrip(tmp_path, separable_features):
    X = separable_features["features"]
    y = (separable_features["sources"] != "real").astype(int)
    model = train_probe(X, y)
    save_probe(model, tmp_path / "m.joblib", {"note": "test"})
    loaded, info = load_probe(tmp_path / "m.joblib")
    assert info == {"note": "test"}
    assert np.allclose(fake_probability(model, X), fake_probability(loaded, X))


def test_extract_and_feature_file_roundtrip(tmp_path, image_tree):
    from atlas_shield.data.folders import scan

    samples = scan(image_tree)
    dummy = lambda imgs: np.array([np.asarray(im, dtype=np.float32).mean(axis=(0, 1)) for im in imgs])
    feats = extract([s.path for s in samples], dummy, batch_size=3, progress=False)
    assert feats.shape == (20, 3)
    save_features(tmp_path / "f.npz", feats, [s.path for s in samples], [s.source for s in samples], {})
    back = load_features(tmp_path / "f.npz")
    assert np.allclose(back["features"], feats)
    assert back["sources"].tolist() == [s.source for s in samples]
