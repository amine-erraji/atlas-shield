"""Tests for the 3-class detector (E10) with fake features: no GPU, no CLIP."""

import numpy as np

from atlas_shield.multiclass import (
    CLASSES, evaluate, labels3, predict3, split_edit_dataset, to_markdown, train3,
)


def make(sources_counts, seed=0):
    """Real near 0, AI-edited shifted on axis 1, AI-generated shifted on axis 0."""
    rng = np.random.default_rng(seed)
    feats, sources = [], []
    for src, n in sources_counts:
        x = rng.normal(size=(n, 8))
        if src.startswith("aiedit_"):
            x[:, 1] += 5
        elif src != "real":
            x[:, 0] += 5
        feats.append(x)
        sources += [src] * n
    return {"features": np.concatenate(feats).astype(np.float32), "sources": np.array(sources),
            "paths": np.array([f"img_{seed}_{i}.jpg" for i in range(len(sources))])}


def test_labels3_uses_folder_names():
    assert list(labels3(["real", "aiedit_qwen", "sdxl"])) == [0, 1, 2]


def test_split_edit_dataset_keeps_edit_models_apart():
    data = make([("real", 40), ("aiedit_a", 20), ("aiedit_b", 20), ("aiedit_c", 20)])
    tr, te, tr_models, te_models = split_edit_dataset(data, 0.7, seed=1)
    assert set(tr_models).isdisjoint(te_models)
    assert set(tr["paths"]).isdisjoint(te["paths"])
    assert set(np.unique(te["sources"])) - {"real"} == set(te_models)


def test_three_classes_are_learned_and_reported():
    train = make([("real", 100), ("aiedit_a", 60), ("aiedit_b", 60), ("gen1", 60), ("gen2", 60)])
    test = make([("real", 50), ("aiedit_c", 40), ("gen3", 40)], seed=5)
    model = train3(train)
    assert np.mean(predict3(model, test["features"]) == np.array([0] * 50 + [1] * 40 + [2] * 40)) > 0.9
    rows = evaluate(model, {"test": test})
    names = [r["group"] for r in rows]
    assert "test: true real" in names and "test: aiedit_c" in names
    for r in rows:
        assert abs(sum(r[c] for c in CLASSES) - 1) < 1e-6
    assert "AI-EDITED" in to_markdown(rows)
