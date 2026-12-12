"""Turn images into CLIP feature vectors.

Why CLIP? CLIP was trained on hundreds of millions of image-text pairs and
was never taught "real vs fake". Ojha et al. (CVPR 2023) showed that a simple
classifier on top of these frozen features generalizes much better to fake
images from UNSEEN generators than a network trained end to end. That is
exactly our research question 1, so it is our image baseline.

The model is frozen: we only run it forward (no training), so this step
needs a GPU for speed but not for memory. It also works on CPU, just slower.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Sequence

import numpy as np
from PIL import Image

DEFAULT_MODEL = "openai/clip-vit-large-patch14"


def pick_device() -> str:
    import torch

    # On AMD GPUs with ROCm, PyTorch still reports the GPU as "cuda".
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class ClipFeatureExtractor:
    """Wraps a Hugging Face CLIP vision model. Call it with a list of PIL images."""

    def __init__(self, model_name: str = DEFAULT_MODEL, device: str | None = None):
        import torch
        from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection

        self.torch = torch
        self.device = device or pick_device()
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.processor = CLIPImageProcessor.from_pretrained(model_name)
        self.model = (
            CLIPVisionModelWithProjection.from_pretrained(model_name, torch_dtype=self.dtype)
            .to(self.device)
            .eval()
        )

    def __call__(self, images: Sequence[Image.Image]) -> np.ndarray:
        torch = self.torch
        with torch.no_grad():
            inputs = self.processor(images=list(images), return_tensors="pt")
            pixels = inputs["pixel_values"].to(self.device, dtype=self.dtype)
            emb = self.model(pixel_values=pixels).image_embeds
            emb = torch.nn.functional.normalize(emb.float(), dim=-1)  # unit length
        return emb.cpu().numpy().astype(np.float32)


def load_rgb(path: str | Path) -> Image.Image:
    try:
        with Image.open(path) as im:
            return im.convert("RGB")
    except Exception as exc:  # corrupt or unsupported file
        raise RuntimeError(f"Could not open image {path}: {exc}") from exc


def extract(
    paths: Sequence[str | Path],
    extractor: Callable[[Sequence[Image.Image]], np.ndarray],
    batch_size: int = 32,
    degrade: Callable[[Image.Image, np.random.Generator], Image.Image] | None = None,
    seed: int = 0,
    progress: bool = True,
) -> np.ndarray:
    """Return an (N, D) array of features, one row per path, in the same order."""
    rng = np.random.default_rng(seed)
    batches = range(0, len(paths), batch_size)
    if progress:
        try:
            from tqdm import tqdm

            batches = tqdm(batches, desc="features", unit="batch")
        except ImportError:
            pass

    chunks = []
    for start in batches:
        imgs = [load_rgb(p) for p in paths[start : start + batch_size]]
        if degrade is not None:
            imgs = [degrade(im, rng) for im in imgs]
        chunks.append(extractor(imgs))
    return np.concatenate(chunks, axis=0)


def save_features(out: str | Path, features, paths, sources, meta: dict) -> None:
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        features=np.asarray(features, dtype=np.float32),
        paths=np.array([str(p) for p in paths]),
        sources=np.array(list(sources)),
        meta=np.array([repr(meta)]),
    )


def load_features(path: str | Path) -> dict:
    """Load a .npz written by save_features. Keys: features, paths, sources."""
    with np.load(path, allow_pickle=False) as z:
        return {
            "features": z["features"],
            "paths": z["paths"].astype(str),
            "sources": z["sources"].astype(str),
        }
