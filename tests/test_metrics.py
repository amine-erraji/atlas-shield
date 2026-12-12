import numpy as np
import pytest

from atlas_shield.eval.metrics import accuracy, auc, ece, eer, summary


def test_perfect_scores():
    y = np.array([0, 0, 1, 1])
    s = np.array([0.1, 0.2, 0.8, 0.9])
    assert auc(y, s) == 1.0
    assert accuracy(y, s) == 1.0
    assert eer(y, s)[0] == 0.0


def test_reversed_scores():
    y = np.array([0, 0, 1, 1])
    s = np.array([0.9, 0.8, 0.2, 0.1])
    assert auc(y, s) == 0.0


def test_random_scores_near_half():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 5000)
    s = rng.random(5000)
    assert abs(auc(y, s) - 0.5) < 0.03
    assert abs(eer(y, s)[0] - 0.5) < 0.03


def test_ece_zero_when_calibrated():
    # 80%-confident predictions that are right 80% of the time
    y = np.array([1] * 8 + [0] * 2)
    p = np.full(10, 0.8)
    assert ece(y, p) == pytest.approx(0.0, abs=1e-9)


def test_ece_high_when_overconfident():
    y = np.array([1] * 5 + [0] * 5)
    p = np.full(10, 0.99)
    assert ece(y, p) == pytest.approx(0.49, abs=1e-6)


def test_single_class_raises():
    with pytest.raises(ValueError):
        auc([1, 1, 1], [0.2, 0.5, 0.9])


def test_summary_keys():
    out = summary(np.array([0, 1, 0, 1]), np.array([0.2, 0.7, 0.4, 0.6]))
    assert {"auc", "accuracy@0.5", "eer", "ece", "n", "n_fake"} <= set(out)
