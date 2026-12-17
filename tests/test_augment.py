import numpy as np
import pytest
from PIL import Image

from atlas_shield.data.augment import get_degrader, jpeg, photo_edit, random_degradation, resize_round_trip, whatsapp_like


@pytest.fixture
def img():
    rng = np.random.default_rng(0)
    return Image.fromarray(rng.integers(0, 256, (300, 400, 3), dtype=np.uint8))


def test_jpeg_keeps_size_and_changes_pixels(img):
    out = jpeg(img, 30)
    assert out.size == img.size and out.mode == "RGB"
    assert not np.array_equal(np.asarray(out), np.asarray(img))


def test_resize_round_trip_keeps_size(img):
    assert resize_round_trip(img, 0.5).size == img.size


def test_whatsapp_like_caps_long_side():
    big = Image.new("RGB", (4000, 2000), "white")
    out = whatsapp_like(big, np.random.default_rng(0), max_side=1600)
    assert max(out.size) == 1600


def test_random_degradation_is_reproducible(img):
    a = random_degradation(img, np.random.default_rng(7))
    b = random_degradation(img, np.random.default_rng(7))
    assert np.array_equal(np.asarray(a), np.asarray(b))


def test_get_degrader():
    assert get_degrader("none") is None
    assert callable(get_degrader("whatsapp"))
    with pytest.raises(ValueError):
        get_degrader("tiktok")


def test_photo_edit_keeps_size_changes_pixels_and_is_reproducible(img):
    a = photo_edit(img, np.random.default_rng(3))
    b = photo_edit(img, np.random.default_rng(3))
    assert a.size == img.size and a.mode == "RGB"
    assert np.array_equal(np.asarray(a), np.asarray(b))
    assert not np.array_equal(np.asarray(a), np.asarray(img))


def test_photo_edit_runs_every_edit(img):
    for seed in range(40):  # many seeds so every edit type is exercised
        assert photo_edit(img, np.random.default_rng(seed)).size == img.size
    assert callable(get_degrader("edit"))
