"""E7 / E8: train on one dataset, test on another. CPU only, seconds.

Examples:
    # E7: trained on GenImage (older generators), tested on OpenFake (modern generators)
    python scripts/cross_dataset.py --train-features features/clean.npz --extra-train features/train_aug.npz \
        --test-features features/openfake.npz --mode cross --out runs/e7_cross

    # E8: add half of the modern generators to training, test on the other half
    python scripts/cross_dataset.py --train-features features/clean.npz --extra-train features/train_aug.npz \
        --test-features features/openfake.npz --mode mixed --out runs/e8_mixed

    # E9: train on GenImage + OpenFake TRAIN split, test on OpenFake TEST split (held-out generators)
    python scripts/cross_dataset.py --train-features features/clean.npz features/openfake_train.npz \
        --extra-train features/train_aug.npz --test-features features/openfake.npz --mode cross --out runs/e9

    # New demo model: trained on BOTH datasets (all rows)
    python scripts/cross_dataset.py --train-features features/clean.npz --extra-train features/train_aug.npz \
        --test-features features/openfake.npz --mode cross --out runs/e7_cross \
        --save-model models/image_probe_v2.joblib --save-npz models/probe_weights_v2.npz
"""

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np

from atlas_shield.cli import parse_with_config
from atlas_shield.cross import _concat, _with_extra, run_cross, run_mixed, to_markdown
from atlas_shield.data.folders import labels_from_sources
from atlas_shield.image.features import load_features
from atlas_shield.image.probe import save_probe, train_probe


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--train-features", nargs="+", default=["features/clean.npz"], dest="train_features",
                   help="one or more feature files to train on (they are combined)")
    p.add_argument("--extra-train", nargs="+", default=None, dest="extra_train",
                   help="one or more files of degraded/edited copies of the training images")
    p.add_argument("--test-features", required=False, default="features/openfake.npz", dest="test_features")
    p.add_argument("--mode", default="cross", choices=["cross", "mixed"])
    p.add_argument("--fraction", type=float, default=0.5, help="mixed mode: share of test generators added to training")
    p.add_argument("--calib-fraction", type=float, default=0.2, dest="calib_fraction")
    p.add_argument("--C", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="runs/cross")
    p.add_argument("--save-model", default=None, dest="save_model",
                   help="also train on ALL rows of both datasets and save the model (.joblib)")
    p.add_argument("--save-npz", default=None, dest="save_npz",
                   help="same model as weights for the demo app (coef + intercept .npz)")
    args = parse_with_config(p, argv)

    train = _concat(*[load_features(f) for f in args.train_features])
    test = load_features(args.test_features)
    extra = _concat(*[load_features(f) for f in args.extra_train]) if args.extra_train else None

    kw = dict(extra=extra, C=args.C, seed=args.seed, calib_fraction=args.calib_fraction)
    results = run_cross(train, test, **kw) if args.mode == "cross" else run_mixed(train, test, fraction=args.fraction, **kw)
    results["settings"] = vars(args)
    results["finished"] = datetime.now().isoformat(timespec="seconds")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(results, indent=2))
    table = to_markdown(results)
    (out / "results.md").write_text(table + "\n")
    print(table)
    if args.mode == "mixed":
        print(f"\nAdded to training: {results['added_generators']}\nTested on: {results['tested_generators']}")
    print(f"\nSaved results to {out}/")

    if args.save_model or args.save_npz:
        everything = _concat(_with_extra(train, extra), test)
        model = train_probe(everything["features"], labels_from_sources(everything["sources"]), C=args.C, seed=args.seed)
        if args.save_model:
            save_probe(model, args.save_model, info={"train": args.train_features, "test": args.test_features, "C": args.C})
            print(f"Saved model trained on all {len(everything['sources'])} rows to {args.save_model}")
        if args.save_npz:
            Path(args.save_npz).parent.mkdir(parents=True, exist_ok=True)
            np.savez(args.save_npz, coef=model.coef_, intercept=model.intercept_)
            print(f"Saved demo weights to {args.save_npz}")


if __name__ == "__main__":
    main()
