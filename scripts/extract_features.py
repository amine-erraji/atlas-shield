"""Step A: turn every image into a CLIP feature vector and save them to one file.

This is the only step that needs the GPU. Run it once per version of the data
(clean, degraded for training, degraded for testing); the experiments then run
in seconds on CPU.

Examples:
    python scripts/extract_features.py --data data/images --out features/clean.npz
    python scripts/extract_features.py --data data/images --out features/train_aug.npz --degrade random --seed 1
    python scripts/extract_features.py --data data/images --out features/whatsapp.npz --degrade whatsapp --seed 2
    python scripts/extract_features.py --data data/openfake --out features/openfake_edit.npz --degrade edit --seed 4
"""

import argparse
import time

from atlas_shield.cli import parse_with_config
from atlas_shield.data.augment import get_degrader
from atlas_shield.data.folders import scan
from atlas_shield.image.features import DEFAULT_MODEL, ClipFeatureExtractor, extract, save_features


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=False, default="data/images", help="folder with real/ and fake/<generator>/")
    p.add_argument("--out", required=False, default="features/clean.npz")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--degrade", default="none", help="none | random | whatsapp | edit | jpeg50")
    p.add_argument("--batch-size", type=int, default=32, dest="batch_size")
    p.add_argument("--limit-per-source", type=int, default=None, dest="limit_per_source",
                   help="use only N images per folder (quick tests)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default=None, help="cuda | cpu | mps (auto if empty)")
    args = parse_with_config(p, argv)

    samples = scan(args.data, args.limit_per_source)
    counts = {}
    for s in samples:
        counts[s.source] = counts.get(s.source, 0) + 1
    print(f"Found {len(samples)} images: {counts}")

    extractor = ClipFeatureExtractor(args.model, device=args.device)
    print(f"Model {args.model} on {extractor.device}, degradation = {args.degrade}")

    t0 = time.time()
    feats = extract(
        [s.path for s in samples],
        extractor,
        batch_size=args.batch_size,
        degrade=get_degrader(args.degrade),
        seed=args.seed,
    )
    save_features(
        args.out, feats, [s.path for s in samples], [s.source for s in samples],
        meta={"model": args.model, "degrade": args.degrade, "seed": args.seed},
    )
    print(f"Saved {feats.shape} to {args.out} in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
