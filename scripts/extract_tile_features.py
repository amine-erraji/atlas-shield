"""CLIP features of the whole image + a grid of tiles (E11). GPU step, like extract_features.py.

Each image gives 1 + grid*grid views (10 for the default 3x3), so it takes about 10x longer
than extract_features.py. The file also contains the normal whole-image features, so it can
be used anywhere a normal feature file is expected.

Examples:
    python scripts/extract_tile_features.py --data data/openfake_edit --out features/aiedit_tiles.npz
    python scripts/extract_tile_features.py --data data/openfake --out features/openfake_tiles.npz
"""

import argparse
import time

from atlas_shield.data.augment import get_degrader
from atlas_shield.data.folders import scan
from atlas_shield.image.features import DEFAULT_MODEL, ClipFeatureExtractor
from atlas_shield.image.tiles import extract_tiles, save_tiles


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--grid", type=int, default=3)
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--degrade", default="none", help="none | random | whatsapp | edit | jpeg50")
    p.add_argument("--batch-size", type=int, default=8, dest="batch_size", help="images per batch")
    p.add_argument("--limit-per-source", type=int, default=None, dest="limit_per_source")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default=None)
    args = p.parse_args(argv)

    samples = scan(args.data, args.limit_per_source)
    print(f"Found {len(samples)} images, grid {args.grid}x{args.grid} -> {1 + args.grid ** 2} views each")
    extractor = ClipFeatureExtractor(args.model, device=args.device)
    t0 = time.time()
    tiles = extract_tiles([s.path for s in samples], extractor, grid=args.grid, batch_size=args.batch_size,
                          degrade=get_degrader(args.degrade), seed=args.seed)
    save_tiles(args.out, tiles, [s.path for s in samples], [s.source for s in samples],
               meta={"model": args.model, "grid": args.grid, "degrade": args.degrade, "seed": args.seed})
    print(f"Saved {tiles.shape} to {args.out} in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
