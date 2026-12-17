"""Region-level features: CLIP on the whole image AND on a grid of tiles (experiment E11).

Why: E10 showed that one whole-image CLIP embedding cannot see local AI edits: an edited
photo and its original have a median cosine similarity of 0.95. Splitting the image into a
grid gives each region its own embedding, so a changed region can stand out.

For each image we store an array of shape (1 + grid*grid, D):
    row 0     the whole image (same view as the normal features)
    rows 1..  the tiles, row by row from the top-left

`tile_summary` turns that into one vector for a classifier:
    whole-image embedding, mean tile embedding, spread of tile embeddings,
    how far the most unusual tile is from the others, and (optionally) the
    AI-probability of every tile under an existing binary probe: max, min,
    spread, and max minus median. One AI-looking tile inside a real-looking
    photo is the pattern we expect for a local AI edit.

The per-tile probabilities are also the heatmap shown in the demo.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Sequence

import numpy as np
from PIL import Image

from atlas_shield.image.features import load_rgb


def tile_views(img: Image.Image, grid: int = 3) -> list[Image.Image]:
    """[whole image, tile(0,0), tile(0,1), ...]. Tiles cover the full image."""
    w, h = img.size
    views = [img]
    for r in range(grid):
        for c in range(grid):
            box = (c * w // grid, r * h // grid, (c + 1) * w // grid, (r + 1) * h // grid)
            views.append(img.crop(box))
    return views


def extract_tiles(
    paths: Sequence[str | Path],
    extractor: Callable[[Sequence[Image.Image]], np.ndarray],
    grid: int = 3,
    batch_size: int = 8,
    degrade: Callable[[Image.Image, np.random.Generator], Image.Image] | None = None,
    seed: int = 0,
    progress: bool = True,
) -> np.ndarray:
    """Return an (N, 1 + grid*grid, D) array. `batch_size` counts images (each gives 1+grid² views)."""
    rng = np.random.default_rng(seed)
    starts = range(0, len(paths), batch_size)
    if progress:
        try:
            from tqdm import tqdm

            starts = tqdm(starts, desc="tiles", unit="batch")
        except ImportError:
            pass
    k = 1 + grid * grid
    out = []
    for s in starts:
        imgs = [load_rgb(p) for p in paths[s : s + batch_size]]
        if degrade is not None:
            imgs = [degrade(im, rng) for im in imgs]
        views = [v for im in imgs for v in tile_views(im, grid)]
        emb = extractor(views)
        out.append(emb.reshape(len(imgs), k, -1))
    return np.concatenate(out, axis=0)


def tile_probs(tiles: np.ndarray, coef: np.ndarray, intercept) -> np.ndarray:
    """AI-probability of every view under a binary probe: (N, 1 + grid²)."""
    z = tiles @ np.asarray(coef).reshape(-1) + float(np.asarray(intercept).reshape(-1)[0])
    return 1 / (1 + np.exp(-z))


def tile_summary(tiles: np.ndarray, coef=None, intercept=None) -> np.ndarray:
    """One feature vector per image from its (1 + grid², D) tile embeddings."""
    whole, t = tiles[:, 0], tiles[:, 1:]
    mean = t.mean(axis=1)
    spread = t.std(axis=1)
    dist = np.linalg.norm(t - mean[:, None, :], axis=2)  # (N, grid²)
    parts = [whole, mean, spread, dist.max(1, keepdims=True), dist.mean(1, keepdims=True),
             (dist.max(1) - np.median(dist, 1))[:, None]]
    if coef is not None:
        p = tile_probs(tiles, coef, intercept)
        pt = p[:, 1:]
        parts += [p[:, :1], pt.max(1, keepdims=True), pt.min(1, keepdims=True), pt.std(1, keepdims=True),
                  (pt.max(1) - np.median(pt, 1))[:, None]]
    return np.concatenate(parts, axis=1).astype(np.float32)


def save_tiles(out, tiles, paths, sources, meta: dict) -> None:
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, features=tiles[:, 0].astype(np.float32), tiles=tiles.astype(np.float16),
                        paths=np.array([str(p) for p in paths]), sources=np.array(list(sources)),
                        meta=np.array([repr(meta)]))


def load_tiles(path) -> dict:
    """Keys: tiles (N, 1+g², D) float32, features (whole image), paths, sources."""
    with np.load(path, allow_pickle=False) as z:
        return {"tiles": z["tiles"].astype(np.float32), "features": z["features"],
                "paths": z["paths"].astype(str), "sources": z["sources"].astype(str)}
