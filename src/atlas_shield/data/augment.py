"""Image degradations that imitate how media is damaged when it is shared.

Fakes in Morocco mostly spread through WhatsApp, TikTok and screenshots, which
resize and re-compress images. A detector that only saw clean images often
fails on these. We use the functions below two ways:

1. Training: add degraded copies of training images (robustness training).
2. Testing: measure how much accuracy drops on degraded test images.

Note: `whatsapp_like` is an approximation (resize + JPEG), not WhatsApp's
exact pipeline. For the real thing, send test images through WhatsApp and
save them; that is part of the in-the-wild test set.
"""

from __future__ import annotations

import io
from typing import Callable

import numpy as np
from PIL import Image, ImageFilter


def jpeg(img: Image.Image, quality: int) -> Image.Image:
    """Re-encode as JPEG at the given quality (1-95)."""
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=int(quality))
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def resize_round_trip(img: Image.Image, scale: float) -> Image.Image:
    """Shrink then enlarge back, which destroys fine detail like a low-res upload."""
    w, h = img.size
    small = img.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.BILINEAR)
    return small.resize((w, h), Image.BILINEAR)


def blur(img: Image.Image, radius: float) -> Image.Image:
    return img.filter(ImageFilter.GaussianBlur(radius=radius))


def whatsapp_like(img: Image.Image, rng: np.random.Generator, max_side: int = 1600) -> Image.Image:
    """Approximate a messaging app: cap the long side, then JPEG at quality 60-85."""
    img = img.convert("RGB")
    w, h = img.size
    if max(w, h) > max_side:
        s = max_side / max(w, h)
        img = img.resize((int(w * s), int(h * s)), Image.BILINEAR)
    return jpeg(img, int(rng.integers(60, 86)))


def random_degradation(img: Image.Image, rng: np.random.Generator) -> Image.Image:
    """Apply ONE randomly chosen degradation. Used for robustness training."""
    choice = int(rng.integers(0, 4))
    if choice == 0:
        return jpeg(img, int(rng.integers(50, 96)))
    if choice == 1:
        return blur(img, float(rng.uniform(0.5, 1.5)))
    if choice == 2:
        return resize_round_trip(img, float(rng.uniform(0.5, 0.9)))
    return whatsapp_like(img, rng)


def get_degrader(name: str) -> Callable[[Image.Image, np.random.Generator], Image.Image] | None:
    """Map a command-line name to a function. 'none' means clean images."""
    table = {
        "none": None,
        "random": random_degradation,
        "whatsapp": whatsapp_like,
        "jpeg50": lambda img, rng: jpeg(img, 50),
    }
    if name not in table:
        raise ValueError(f"Unknown degradation '{name}'. Choose from {sorted(table)}")
    return table[name]
