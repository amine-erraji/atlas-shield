"""Find images on disk, label them, and split them for experiments.

Expected folder layout (one sub-folder per AI generator):

    data_root/
        real/                 real photos (sub-folders are fine)
        fake/
            ldm/              images made by one generator
            glide/            images made by another generator
            ...

Label convention used everywhere in this project:
    0 = real, 1 = fake
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
REAL = "real"


@dataclass(frozen=True)
class Sample:
    path: Path
    label: int   # 0 = real, 1 = fake
    source: str  # "real" or the generator name (the fake/ sub-folder)


def _images_in(folder: Path) -> list[Path]:
    return sorted(
        p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )


def scan(root: str | Path, limit_per_source: int | None = None) -> list[Sample]:
    """Return every image under root/real and root/fake/<generator>/."""
    root = Path(root)
    real_dir, fake_dir = root / "real", root / "fake"
    if not real_dir.is_dir() or not fake_dir.is_dir():
        raise FileNotFoundError(
            f"Expected {real_dir} and {fake_dir}. See README, section 'Prepare the data'."
        )

    real = _images_in(real_dir)[:limit_per_source]
    samples = [Sample(p, 0, REAL) for p in real]

    for gen_dir in sorted(d for d in fake_dir.iterdir() if d.is_dir()):
        fakes = _images_in(gen_dir)[:limit_per_source]
        samples += [Sample(p, 1, gen_dir.name) for p in fakes]

    if not real:
        raise ValueError(f"No images found in {real_dir}")
    if not any(s.label == 1 for s in samples):
        raise ValueError(f"No images found in any sub-folder of {fake_dir}")
    return samples


def labels_from_sources(sources: Sequence[str]) -> np.ndarray:
    return np.array([0 if s == REAL else 1 for s in sources], dtype=np.int64)


def generators(sources: Sequence[str]) -> list[str]:
    return sorted({s for s in sources if s != REAL})


def split_random(
    sources: Sequence[str], test_fraction: float = 0.2, seed: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """Random split, stratified by source, so every generator appears in train and test.

    Returns (train_indices, test_indices).
    """
    sources = np.asarray(sources)
    rng = np.random.default_rng(seed)
    train, test = [], []
    for src in sorted(set(sources.tolist())):
        idx = np.flatnonzero(sources == src)
        if len(idx) < 2:
            raise ValueError(f"Source '{src}' has fewer than 2 images; cannot split it.")
        rng.shuffle(idx)
        n_test = min(len(idx) - 1, max(1, int(round(len(idx) * test_fraction))))
        test.extend(idx[:n_test])
        train.extend(idx[n_test:])
    return np.sort(np.array(train)), np.sort(np.array(test))


def split_leave_one_out(
    sources: Sequence[str], held_out: str, test_fraction: float = 0.2, seed: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """Train on every generator EXCEPT `held_out`; test on `held_out`.

    This is the key experiment for research question 1: does the detector catch
    fakes from a generator it has never seen?

    Real images are split once: a held-back slice goes to the test set so that
    no real image is ever in both train and test.
    """
    sources = np.asarray(sources)
    if held_out not in generators(sources):
        raise ValueError(f"Unknown generator '{held_out}'. Known: {generators(sources)}")

    rng = np.random.default_rng(seed)
    real_idx = np.flatnonzero(sources == REAL)
    rng.shuffle(real_idx)
    n_test_real = max(1, int(round(len(real_idx) * test_fraction)))
    test_real, train_real = real_idx[:n_test_real], real_idx[n_test_real:]

    train_fake = np.flatnonzero((sources != REAL) & (sources != held_out))
    test_fake = np.flatnonzero(sources == held_out)
    if len(train_fake) == 0:
        raise ValueError("Leave-one-out needs at least 2 generators in fake/.")

    train = np.sort(np.concatenate([train_real, train_fake]))
    test = np.sort(np.concatenate([test_real, test_fake]))
    return train, test
