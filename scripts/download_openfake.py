"""Download a small, balanced sample of OpenFake into our folder layout.

OpenFake (ComplexDataLab/OpenFake, CC-BY-NC-4.0) labels every image with the generator that made it,
including modern tools (gpt-image, nano-banana, imagen, midjourney-6/7, flux, sd-3.5 ...).
Its "test" split uses held-out generators and different real-image sources.

The dataset is huge (terabytes), so we STREAM it and keep only:
    --per-generator N fake images for each generator
    --real N          real images (kept in real/<source>/)
and stop after --max-rows rows were read.

Every image is saved the same way (RGB JPEG, quality 95, shorter side at most 512 px), so
real and fake images cannot be told apart by file format or size.

Example (Kaggle, internet on):
    python scripts/download_openfake.py --out data/openfake --per-generator 150 --real 1500
"""

import argparse
import re
from collections import Counter
from pathlib import Path

from PIL import Image


def safe_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(name)).strip("_") or "unknown"


def prepare(img: Image.Image, max_short_side: int = 512) -> Image.Image:
    img = img.convert("RGB")
    w, h = img.size
    s = max_short_side / min(w, h)
    if s < 1:
        img = img.resize((round(w * s), round(h * s)), Image.BICUBIC)
    return img


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", default="ComplexDataLab/OpenFake")
    p.add_argument("--config", default="core", dest="ds_config")
    p.add_argument("--split", default="test")
    p.add_argument("--out", default="data/openfake")
    p.add_argument("--per-generator", type=int, default=150, dest="per_generator")
    p.add_argument("--real", type=int, default=1500, help="total real images")
    p.add_argument("--real-per-source", type=int, default=None, dest="real_per_source",
                   help="at most N real images from each real source (laion, pexels, docci ...), for variety")
    p.add_argument("--shuffle", action="store_true",
                   help="shuffle the stream (shard order + buffer) so the sample covers many generators and sources")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-rows", type=int, default=60000, dest="max_rows")
    p.add_argument("--min-per-generator", type=int, default=30, dest="min_per_generator",
                   help="generators with fewer images than this are deleted at the end")
    args = p.parse_args(argv)

    from datasets import load_dataset

    ds = load_dataset(args.dataset, args.ds_config, split=args.split, streaming=True)
    if args.shuffle:
        ds = ds.shuffle(seed=args.seed, buffer_size=500)
    label_feature = ds.features.get("label") if ds.features else None

    def is_real(label) -> bool:
        if isinstance(label, str):
            return label.lower() == "real"
        names = getattr(label_feature, "names", None)
        return names[label].lower() == "real" if names else int(label) == 0

    root = Path(args.out)
    fake_count, real_count, real_by_source = Counter(), 0, Counter()
    for i, ex in enumerate(ds):
        if i >= args.max_rows:
            break
        real = is_real(ex["label"])
        source = safe_name(ex.get("model") or "unknown")
        if real:
            if real_count >= args.real:
                continue
            if args.real_per_source is not None and real_by_source[source] >= args.real_per_source:
                continue
            folder = root / "real" / source
        else:
            if fake_count[source] >= args.per_generator:
                continue
            folder = root / "fake" / source
        try:
            img = prepare(ex["image"])
        except Exception as exc:  # broken image: skip it
            print(f"skip row {i}: {exc}")
            continue
        folder.mkdir(parents=True, exist_ok=True)
        n = real_count if real else fake_count[source]
        img.save(folder / f"{source}_{n:05d}.jpg", quality=95)
        if real:
            real_count += 1
            real_by_source[source] += 1
        else:
            fake_count[source] += 1
        if i % 1000 == 0:
            print(f"row {i}: {real_count} real, {sum(fake_count.values())} fake from {len(fake_count)} generators")

    small = [g for g, n in fake_count.items() if n < args.min_per_generator]
    for g in small:
        for f in (root / "fake" / g).glob("*"):
            f.unlink()
        (root / "fake" / g).rmdir()
    kept = {g: n for g, n in sorted(fake_count.items()) if g not in small}
    print(f"\nReal images by source: {dict(sorted(real_by_source.items()))}")
    print(f"\nDone. {real_count} real images, {sum(kept.values())} fake images from {len(kept)} generators:")
    for g, n in kept.items():
        print(f"  {g}: {n}")
    if small:
        print(f"Removed (fewer than {args.min_per_generator} images): {small}")


if __name__ == "__main__":
    import os
    import sys

    main()
    sys.stdout.flush()
    # The streaming dataset can leave background download threads running, which keeps
    # the process (and a notebook cell) alive forever after "Done.". All files are saved
    # at this point, so exit immediately.
    os._exit(0)
