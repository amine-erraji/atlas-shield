"""Tests for region-level (tile) features (E11), with a fake extractor: no GPU, no CLIP."""

import numpy as np
from PIL import Image

from atlas_shield.image.tiles import extract_tiles, tile_probs, tile_summary, tile_views


def test_tile_views_cover_the_image():
    img = Image.new("RGB", (300, 200))
    views = tile_views(img, grid=3)
    assert len(views) == 10 and views[0].size == (300, 200)
    assert sum(v.size[0] * v.size[1] for v in views[1:]) == 300 * 200


def test_extract_tiles_shape(tmp_path):
    for i in range(3):
        Image.new("RGB", (64, 48), (i * 40, 0, 0)).save(tmp_path / f"{i}.png")
    fake_extractor = lambda imgs: np.ones((len(imgs), 5), dtype=np.float32)  # noqa: E731
    t = extract_tiles(sorted(tmp_path.glob("*.png")), fake_extractor, grid=2, batch_size=2, progress=False)
    assert t.shape == (3, 5, 5)


def test_tile_summary_flags_one_odd_tile():
    rng = np.random.default_rng(0)
    base = rng.normal(size=(1, 1, 8)).repeat(10, axis=1)       # 10 identical views
    edited = base.copy()
    edited[0, 4] += 3                                            # one tile changed
    coef, intercept = np.ones(8), np.array([0.0])
    s_base, s_edit = tile_summary(base, coef, intercept), tile_summary(edited, coef, intercept)
    assert s_base.shape == s_edit.shape
    # disagreement and max-minus-median features grow when one tile differs
    assert s_edit[0, -1] > s_base[0, -1] and s_edit[0, 3 * 8] > s_base[0, 3 * 8]
    assert tile_probs(edited, coef, intercept).shape == (1, 10)
