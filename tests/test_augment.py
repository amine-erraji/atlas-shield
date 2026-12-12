import numpy as np
import pytest
from PIL import Image

from atlas_shield.data.augment import get_degrader, jpeg, random_degradation, resize_round_trip, whatsapp_like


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
