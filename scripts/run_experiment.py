"""Step B: train the linear probe on cached features and evaluate it. CPU only, seconds.

Examples:
    # E1: does the pipeline work at all? (random split)
    python scripts/run_experiment.py --features features/clean.npz --mode random --out runs/e1_random

    # E2: does it catch fakes from generators it never saw?
    python scripts/run_experiment.py --features features/clean.npz --mode leave_one_out --out runs/e2_loo

    # E6: robustness - train clean, test on WhatsApp-like copies
    python scripts/run_experiment.py --features features/clean.npz --test-features features/whatsapp.npz \
        --mode leave_one_out --out runs/e6_whatsapp_no_aug

    # E6: same test, but with robustness training
    python scripts/run_experiment.py --features features/clean.npz --extra-train features/train_aug.npz \
        --test-features features/whatsapp.npz --mode leave_one_out --out runs/e6_whatsapp_aug

    # Save a final model (trained on ALL images) for predict.py
    python scripts/run_experiment.py --features features/clean.npz --extra-train features/train_aug.npz \
        --mode random --out runs/final --save-model models/image_probe.joblib
"""

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np

from atlas_shield.cli import parse_with_config
from atlas_shield.data.folders import labels_from_sources
from atlas_shield.experiments import run_leave_one_out, run_random, to_markdown
from atlas_shield.image.features import load_features
from atlas_shield.image.probe import save_probe, train_probe


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--features", default="features/clean.npz")
    p.add_argument("--extra-train", default=None, dest="extra_train", help="degraded copies for robustness training")
    p.add_argument("--test-features", default=None, dest="test_features", help="degraded copies to test on")
    p.add_argument("--mode", default="leave_one_out", choices=["random", "leave_one_out"])
    p.add_argument("--C", type=float, default=1.0, help="regularisation strength (smaller = simpler)")
    p.add_argument("--test-fraction", type=float, default=0.2, dest="test_fraction")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="runs/latest")
    p.add_argument("--save-model", default=None, dest="save_model")
    args = parse_with_config(p, argv)

    data = load_features(args.features)
    extra = load_features(args.extra_train) if args.extra_train else None
    override = load_features(args.test_features) if args.test_features else None

    run = run_random if args.mode == "random" else run_leave_one_out
    results = run(data, test_fraction=args.test_fraction, seed=args.seed,
                  extra_train=extra, test_override=override, C=args.C)
    results["settings"] = vars(args)
    results["finished"] = datetime.now().isoformat(timespec="seconds")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(results, indent=2))
    table = to_markdown(results)
    (out / "results.md").write_text(table + "\n")
    print(table)
    print(f"\nSaved results to {out}/")

    if args.save_model:
        X, y = data["features"], labels_from_sources(data["sources"])
        if extra is not None:
            X = np.concatenate([X, extra["features"]])
            y = np.concatenate([y, labels_from_sources(extra["sources"])])
        model = train_probe(X, y, C=args.C, seed=args.seed)
        save_probe(model, args.save_model, info={"features": args.features, "C": args.C})
        print(f"Saved final model (trained on all {len(y)} rows) to {args.save_model}")


if __name__ == "__main__":
    main()
