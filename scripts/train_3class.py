"""E10: train and test the 3-class detector (REAL / AI-EDITED / AI-GENERATED). CPU, seconds.

Training data:
    --train-features   real + AI-generated feature files (e.g. GenImage clean, OpenFake train)
    --edit-features    AI-edit dataset (download_openfake_edit.py); split BY EDIT MODEL, so the
                       AI-edited test images come from editing tools never seen in training
    --extra-train      edited / degraded copies of training images (photo_edit, whatsapp ...).
                       They keep their original label: an edited real photo is still REAL.
Test data:
    --test-features    held-out sets (e.g. OpenFake test: unseen generators)
    --test-edited      the same test images with ordinary edits (extract_features --degrade edit).
                       Their real photos must still be answered REAL.

Example (Kaggle):
    python scripts/train_3class.py \\
        --train-features features/clean.npz features/openfake_train.npz \\
        --extra-train features/train_aug.npz features/openfake_train_edit.npz features/aiedit_edit.npz \\
        --edit-features features/aiedit.npz \\
        --test-features features/openfake.npz --test-edited features/openfake_edit.npz \\
        --out runs/e10 --save-npz models/probe3_v4.npz
"""

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np

from atlas_shield.image.features import load_features
from atlas_shield.multiclass import (
    CLASSES, concat, evaluate, labels3, split_edit_dataset, to_markdown, train3, with_extra,
)


def load_many(paths):
    return concat(*[load_features(p) for p in paths]) if paths else None


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--train-features", nargs="+", required=True, dest="train_features")
    p.add_argument("--edit-features", nargs="+", default=None, dest="edit_features")
    p.add_argument("--extra-train", nargs="+", default=None, dest="extra_train")
    p.add_argument("--test-features", nargs="+", default=None, dest="test_features")
    p.add_argument("--test-edited", nargs="+", default=None, dest="test_edited")
    p.add_argument("--edit-train-fraction", type=float, default=0.7, dest="edit_train_fraction")
    p.add_argument("--C", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="runs/e10")
    p.add_argument("--save-npz", default=None, dest="save_npz",
                   help="also train on ALL data and save coef (3x768) + intercept (3) for the demo")
    args = p.parse_args(argv)

    train = load_many(args.train_features)
    extra = load_many(args.extra_train)
    edit = load_many(args.edit_features)

    tests = {}
    info = {}
    if edit is not None:
        edit_train, edit_test, tr_models, te_models = split_edit_dataset(edit, args.edit_train_fraction, args.seed)
        train = concat(train, edit_train)
        tests["AI-edit set (unseen edit tools)"] = edit_test
        info |= {"edit_models_train": tr_models, "edit_models_test": te_models}
    for path in args.test_features or []:
        tests[Path(path).stem] = load_features(path)
    for path in args.test_edited or []:
        tests[Path(path).stem + " (ordinary edits)"] = load_features(path)

    fit = with_extra(train, extra)
    counts = {c: int(np.sum(labels3(fit["sources"]) == i)) for i, c in enumerate(CLASSES)}
    print(f"Training rows: {len(fit['sources'])} {counts}")
    model = train3(fit, C=args.C, seed=args.seed)

    rows = evaluate(model, tests)
    table = to_markdown(rows)
    print(table)
    if info:
        print(f"\nAI-edit models in training: {info['edit_models_train']}\nAI-edit models only in test: {info['edit_models_test']}")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.md").write_text(table + "\n")
    (out / "results.json").write_text(json.dumps({
        "rows": rows, "train_counts": counts, **info, "settings": vars(args),
        "finished": datetime.now().isoformat(timespec="seconds"),
    }, indent=2))
    print(f"\nSaved results to {out}/")

    if args.save_npz:
        everything = with_extra(concat(train, *(tests[k] for k in tests if "(ordinary edits)" not in k)), extra)
        final = train3(everything, C=args.C, seed=args.seed)
        Path(args.save_npz).parent.mkdir(parents=True, exist_ok=True)
        np.savez(args.save_npz, coef=final.coef_, intercept=final.intercept_,
                 classes=np.array(CLASSES))
        print(f"Saved 3-class demo weights (trained on {len(everything['sources'])} rows) to {args.save_npz}")


if __name__ == "__main__":
    main()
