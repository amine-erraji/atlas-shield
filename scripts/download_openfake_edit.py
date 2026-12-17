"""Download AI-EDITED photos (and their real originals) from OpenFake's `supplement_edit` config.

Each row of `supplement_edit` holds a real photo (`source_image`, from COCO 2017 / YFCC) and the same
photo after an AI editing model changed it following an instruction (`image`), made by one of
11 instruction-editing models (FLUX.2, Qwen-Image-Edit, LongCat, JoyAI, SDXL-InstructPix2Pix ...).

Folder layout written (works with scripts/extract_features.py as it is):

    <out>/real/edit_source/      the ORIGINAL real photos (label: real)
    <out>/fake/aiedit_<model>/   the AI-edited versions   (label: AI-edited, see atlas_shield.multiclass)

The `aiedit_` prefix is what tells the 3-class experiments that these are AI-edited, not fully
AI-generated. A metadata.csv lists the edit model, edit type and instruction of every edited image.

All images are saved the same way (RGB JPEG q95, shorter side <= 512 px), so file format cannot be a clue.
Licence: edits inherit their source photo's licence (Flickr-derived); research use only.

Example (Kaggle, internet on):
    python scripts/download_openfake_edit.py --out data/openfake_edit --per-model 150 --max-rows 6000
"""

import argparse
import csv
import os
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from download_openfake import prepare, safe_name  # noqa: E402


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", default="ComplexDataLab/OpenFake")
    p.add_argument("--config", default="supplement_edit", dest="ds_config")
    p.add_argument("--split", default="train")
    p.add_argument("--out", default="data/openfake_edit")
    p.add_argument("--per-model", type=int, default=150, dest="per_model", help="edited images per edit model")
    p.add_argument("--no-source", action="store_true", dest="no_source",
                   help="do not save the original real photos")
    p.add_argument("--max-rows", type=int, default=6000, dest="max_rows")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)

    from datasets import load_dataset

    ds = load_dataset(args.dataset, args.ds_config, split=args.split, streaming=True)
    ds = ds.shuffle(seed=args.seed, buffer_size=200)  # many edit models, not just the first shard

    root = Path(args.out)
    real_dir = root / "real" / "edit_source"
    real_dir.mkdir(parents=True, exist_ok=True)
    count, n_real, seen_sources = Counter(), 0, set()
    meta_path = root / "metadata.csv"
    with open(meta_path, "w", newline="", encoding="utf-8") as fh:
        meta = csv.writer(fh)
        meta.writerow(["path", "source_path", "model", "edit_family", "edit_type", "difficulty", "instruction"])
        for i, ex in enumerate(ds):
            if i >= args.max_rows:
                break
            model = safe_name(ex.get("model") or "unknown")
            if count[model] >= args.per_model:
                continue
            try:
                edited = prepare(ex["image"])
                source = None if args.no_source else prepare(ex["source_image"])
            except Exception as exc:  # broken image: skip the pair
                print(f"skip row {i}: {exc}")
                continue
            folder = root / "fake" / f"aiedit_{model}"
            folder.mkdir(parents=True, exist_ok=True)
            out = folder / f"{model}_{count[model]:05d}.jpg"
            edited.save(out, quality=95)
            src_out = ""
            sid = ex.get("source_sha256") or ex.get("source_id")
            if source is not None and sid not in seen_sources:  # one copy of each original
                seen_sources.add(sid)
                src_path = real_dir / f"src_{n_real:05d}.jpg"
                source.save(src_path, quality=95)
                src_out, n_real = str(src_path), n_real + 1
            count[model] += 1
            meta.writerow([str(out), src_out, model, ex.get("edit_family"), ex.get("edit_type"),
                           ex.get("difficulty"), (ex.get("instruction") or "")[:200]])
            if i % 500 == 0:
                print(f"row {i}: {sum(count.values())} edited from {len(count)} models, {n_real} originals")

    print(f"\nDone. {sum(count.values())} AI-edited images from {len(count)} edit models, {n_real} original real photos:")
    for m, n in sorted(count.items()):
        print(f"  aiedit_{m}: {n}")
    print(f"Metadata: {meta_path}")


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    os._exit(0)  # streaming threads can keep the process alive after "Done."
