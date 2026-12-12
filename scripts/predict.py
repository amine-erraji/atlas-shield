"""Step C: check one or more images with a saved model.

    python scripts/predict.py photo1.jpg photo2.png --model models/image_probe.joblib

Prints REAL, FAKE or NOT SURE. Scores between --low and --high are reported as
NOT SURE instead of guessing; the band is a starting point and should later be
set from validation data (see the calibration part of the proposal).
"""

import argparse

from atlas_shield.image.features import DEFAULT_MODEL, ClipFeatureExtractor, load_rgb
from atlas_shield.image.probe import fake_probability, load_probe


def verdict(p_fake: float, low: float, high: float) -> str:
    if p_fake >= high:
        return "FAKE"
    if p_fake <= low:
        return "REAL"
    return "NOT SURE"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("images", nargs="+")
    p.add_argument("--model", default="models/image_probe.joblib")
    p.add_argument("--clip", default=DEFAULT_MODEL, help="must be the same CLIP model used for training")
    p.add_argument("--low", type=float, default=0.35)
    p.add_argument("--high", type=float, default=0.65)
    args = p.parse_args(argv)

    probe, info = load_probe(args.model)
    extractor = ClipFeatureExtractor(args.clip)
    for path in args.images:
        feats = extractor([load_rgb(path)])
        score = float(fake_probability(probe, feats)[0])
        print(f"{verdict(score, args.low, args.high):9s} p(fake)={score:.3f}  {path}")


if __name__ == "__main__":
    main()
