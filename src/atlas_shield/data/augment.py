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
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageOps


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


# ---- ordinary photo edits ---------------------------------------------------------
# People edit real photos before sharing them: filters, brightness, crops, captions.
# None of these makes a photo AI-generated, but a detector that only saw untouched
# originals calls them "fake". `photo_edit` applies 2-4 such edits so training can
# include edited copies with their ORIGINAL label (real stays real, fake stays fake).


def _tint(img: Image.Image, rng: np.random.Generator) -> Image.Image:
    """Warm or cool colour cast, like a phone filter."""
    arr = np.asarray(img, dtype=np.float32)
    shift = rng.uniform(-18, 18)
    arr[..., 0] += shift
    arr[..., 2] -= shift
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def _vignette(img: Image.Image, rng: np.random.Generator) -> Image.Image:
    w, h = img.size
    y, x = np.ogrid[:h, :w]
    d = np.sqrt(((x - w / 2) / (w / 2)) ** 2 + ((y - h / 2) / (h / 2)) ** 2)
    mask = 1 - float(rng.uniform(0.15, 0.4)) * np.clip(d - 0.4, 0, 1)
    arr = np.asarray(img, dtype=np.float32) * mask[..., None]
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def _crop(img: Image.Image, rng: np.random.Generator) -> Image.Image:
    w, h = img.size
    s = float(rng.uniform(0.7, 0.95))
    cw, ch = int(w * s), int(h * s)
    x, y = int(rng.integers(0, w - cw + 1)), int(rng.integers(0, h - ch + 1))
    return img.crop((x, y, x + cw, y + ch)).resize((w, h), Image.BICUBIC)


def _caption(img: Image.Image, rng: np.random.Generator) -> Image.Image:
    """A text bar like a caption, meme text or a sticker."""
    img = img.copy()
    w, h = img.size
    draw = ImageDraw.Draw(img)
    bar = max(12, int(h * rng.uniform(0.06, 0.12)))
    top = int(rng.integers(0, 2)) == 0
    y0 = 0 if top else h - bar
    colour = tuple(int(c) for c in rng.integers(0, 256, 3))
    draw.rectangle((0, y0, w, y0 + bar), fill=colour)
    text_colour = (0, 0, 0) if sum(colour) > 380 else (255, 255, 255)
    draw.text((int(w * 0.05), y0 + bar // 4), "SAMPLE TEXT 2026", fill=text_colour)
    return img


_EDITS = [
    lambda im, r: ImageEnhance.Brightness(im).enhance(float(r.uniform(0.7, 1.3))),
    lambda im, r: ImageEnhance.Contrast(im).enhance(float(r.uniform(0.7, 1.4))),
    lambda im, r: ImageEnhance.Color(im).enhance(float(r.uniform(0.3, 1.6))),  # saturation, incl. near-B&W
    lambda im, r: im.filter(ImageFilter.UnsharpMask(radius=2, percent=int(r.integers(60, 160)))),
    _tint,
    _vignette,
    _crop,
    _caption,
    lambda im, r: ImageOps.mirror(im),
    lambda im, r: ImageOps.autocontrast(im, cutoff=float(r.uniform(0, 3))),
]


def photo_edit(img: Image.Image, rng: np.random.Generator) -> Image.Image:
    """Apply 2-4 random ordinary edits, then save as JPEG like an editing app would."""
    img = img.convert("RGB")
    for i in rng.choice(len(_EDITS), size=int(rng.integers(2, 5)), replace=False):
        img = _EDITS[int(i)](img, rng)
    return jpeg(img, int(rng.integers(75, 96)))


def get_degrader(name: str) -> Callable[[Image.Image, np.random.Generator], Image.Image] | None:
    """Map a command-line name to a function. 'none' means clean images."""
    table = {
        "none": None,
        "random": random_degradation,
        "whatsapp": whatsapp_like,
        "edit": photo_edit,
        "jpeg50": lambda img, rng: jpeg(img, 50),
    }
    if name not in table:
        raise ValueError(f"Unknown degradation '{name}'. Choose from {sorted(table)}")
    return table[name]
