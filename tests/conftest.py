import numpy as np
import pytest
from PIL import Image


@pytest.fixture
def image_tree(tmp_path):
    """A tiny data folder: 10 real, 6 from gen_a, 4 from gen_b (random noise images)."""
    rng = np.random.default_rng(0)

    def make(folder, n):
        folder.mkdir(parents=True, exist_ok=True)
        for i in range(n):
            arr = rng.integers(0, 256, size=(40, 60, 3), dtype=np.uint8)
            Image.fromarray(arr).save(folder / f"img_{i}.png")

    make(tmp_path / "real" / "camera1", 6)
    make(tmp_path / "real" / "camera2", 4)
    make(tmp_path / "fake" / "gen_a", 6)
    make(tmp_path / "fake" / "gen_b", 4)
    (tmp_path / "real" / "notes.txt").write_text("not an image")
    return tmp_path


@pytest.fixture
def separable_features():
    """Fake 'CLIP features' where fakes from every generator share one direction."""
    rng = np.random.default_rng(1)
    sources, feats = [], []
    shift = np.zeros(16)
    shift[0] = 3.0
    for src, n in [("real", 120), ("gen_a", 60), ("gen_b", 60), ("gen_c", 60)]:
        x = rng.normal(size=(n, 16))
        if src != "real":
            x += shift
            x[:, 1] += {"gen_a": 1.0, "gen_b": -1.0, "gen_c": 0.5}[src]  # generator-specific trace
        feats.append(x)
        sources += [src] * n
    feats = np.concatenate(feats).astype(np.float32)
    paths = np.array([f"img_{i}.png" for i in range(len(sources))])
    return {"features": feats, "sources": np.array(sources), "paths": paths}
