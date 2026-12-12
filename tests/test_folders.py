import numpy as np
import pytest

from atlas_shield.data.folders import (
    generators,
    labels_from_sources,
    scan,
    split_leave_one_out,
    split_random,
)


def test_scan_finds_and_labels_images(image_tree):
    samples = scan(image_tree)
    assert len(samples) == 20  # the .txt file is ignored
    assert sum(s.label == 0 for s in samples) == 10
    assert {s.source for s in samples} == {"real", "gen_a", "gen_b"}


def test_scan_limit_per_source(image_tree):
    samples = scan(image_tree, limit_per_source=3)
    assert len(samples) == 9


def test_scan_missing_folder(tmp_path):
    with pytest.raises(FileNotFoundError):
        scan(tmp_path)


def test_labels_and_generators():
    src = ["real", "gen_b", "gen_a", "real"]
    assert labels_from_sources(src).tolist() == [0, 1, 1, 0]
    assert generators(src) == ["gen_a", "gen_b"]


def test_random_split_is_disjoint_and_covers_every_source(separable_features):
    src = separable_features["sources"]
    train, test = split_random(src, 0.2, seed=0)
    assert set(train).isdisjoint(test)
    assert len(train) + len(test) == len(src)
    for s in set(src):
        assert s in set(src[test]) and s in set(src[train])


def test_random_split_is_reproducible(separable_features):
    a = split_random(separable_features["sources"], seed=3)
    b = split_random(separable_features["sources"], seed=3)
    assert all(np.array_equal(x, y) for x, y in zip(a, b))


def test_leave_one_out_never_trains_on_held_out(separable_features):
    src = separable_features["sources"]
    train, test = split_leave_one_out(src, "gen_b", 0.2, seed=0)
    assert "gen_b" not in set(src[train])
    assert set(src[test]) == {"real", "gen_b"}
    assert set(train).isdisjoint(test)  # no real image in both


def test_leave_one_out_unknown_generator(separable_features):
    with pytest.raises(ValueError):
        split_leave_one_out(separable_features["sources"], "nope")
