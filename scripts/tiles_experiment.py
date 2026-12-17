"""E11: do tile (region) features detect local AI edits better than whole-image features?

Both models are trained and tested on exactly the same split:
  - AI-edit set: split BY EDIT MODEL (test edit tools never seen in training); originals split too
  - OpenFake test sample: split BY GENERATOR (half the generators and half the real photos for training)
Model A uses the whole-image CLIP feature only (like E10).
Model B uses tile_summary: whole image + tile embeddings + tile disagreement + per-tile AI probability
(from the binary probe given with --probe, e.g. the demo's v3 weights).

Example (Kaggle):
    python scripts/tiles_experiment.py --edit-tiles features/aiedit_tiles.npz \\
        --openfake-tiles features/openfake_tiles.npz --probe demo/probe_weights.npz --out runs/e11
"""

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np

from atlas_shield.cross import split_mixed
from atlas_shield.image.tiles import load_tiles, tile_summary
from atlas_shield.multiclass import concat, evaluate, split_edit_dataset, to_markdown, train3

KEYS = ("tiles", "features", "sources", "paths")


def sub(d, idx):
    return {k: d[k][idx] for k in KEYS}


def cat(*ds):
    return {k: np.concatenate([d[k] for d in ds]) for k in KEYS}


def as_features(d, mode, coef, intercept):
    feats = d["tiles"][:, 0] if mode == "whole" else tile_summary(d["tiles"], coef, intercept)
    return {"features": feats, "sources": d["sources"], "paths": d["paths"]}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--edit-tiles", required=True, dest="edit_tiles")
    p.add_argument("--openfake-tiles", required=True, dest="openfake_tiles")
    p.add_argument("--probe", default=None, help=".npz with coef + intercept of a binary probe")
    p.add_argument("--edit-train-fraction", type=float, default=0.7, dest="edit_train_fraction")
    p.add_argument("--C", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="runs/e11")
    p.add_argument("--save-npz", default=None, dest="save_npz",
                   help="also save the tile model (B) trained on all rows, for the demo")
    args = p.parse_args(argv)

    coef = intercept = None
    if args.probe:
        z = np.load(args.probe)
        coef, intercept = z["coef"], z["intercept"]

    edit, of = load_tiles(args.edit_tiles), load_tiles(args.openfake_tiles)
    e_idx = {pth: i for i, pth in enumerate(edit["paths"])}
    e_tr, e_te, tr_models, te_models = split_edit_dataset(
        {"features": np.arange(len(edit["paths"])), "sources": edit["sources"], "paths": edit["paths"]},
        args.edit_train_fraction, args.seed)
    e_tr, e_te = sub(edit, e_tr["features"]), sub(edit, e_te["features"])
    o_tr, o_te, add_gens, test_gens = split_mixed(
        {"features": np.arange(len(of["paths"])), "sources": of["sources"], "paths": of["paths"]}, 0.5, args.seed)
    o_tr, o_te = sub(of, o_tr["features"]), sub(of, o_te["features"])
    train = cat(e_tr, o_tr)

    report, md = {}, []
    for mode, title in [("whole", "A: whole image only"), ("tiles", "B: whole image + 3x3 tiles")]:
        model = train3(as_features(train, mode, coef, intercept), C=args.C, seed=args.seed)
        rows = evaluate(model, {"AI-edit (unseen tools)": as_features(e_te, mode, coef, intercept),
                                "OpenFake (unseen generators)": as_features(o_te, mode, coef, intercept)})
        report[mode] = rows
        md += [f"### {title}", to_markdown(rows), ""]
    text = "\n".join(md)
    print(text)
    print(f"Edit tools in training: {tr_models}\nEdit tools only in test: {te_models}")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.md").write_text(text + "\n")
    (out / "results.json").write_text(json.dumps({
        "results": report, "edit_models_train": tr_models, "edit_models_test": te_models,
        "openfake_generators_train": add_gens, "openfake_generators_test": test_gens,
        "settings": vars(args), "finished": datetime.now().isoformat(timespec="seconds")}, indent=2))
    print(f"\nSaved results to {out}/")

    if args.save_npz:
        everything = cat(edit, of)
        final = train3(as_features(everything, "tiles", coef, intercept), C=args.C, seed=args.seed)
        Path(args.save_npz).parent.mkdir(parents=True, exist_ok=True)
        np.savez(args.save_npz, coef=final.coef_, intercept=final.intercept_,
                 classes=np.array(["real", "ai_edited", "ai_generated"]))
        print(f"Saved tile model to {args.save_npz}")


if __name__ == "__main__":
    main()
