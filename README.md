# Atlas Shield — Step 1: AI-generated image detector

Detects whether an image is a real photo or made by an AI generator, and tests
whether it still works on generators it **never saw** during training
(research question 1 of the capstone).

**How it works:** a frozen CLIP model turns each image into a 768-number
"description" (feature vector). A small classifier (logistic regression) learns
to separate real from fake using those numbers. Only the small classifier is
trained, so it runs on any laptop.

```
image ──► CLIP ViT-L/14 (frozen, GPU) ──► 768 features ──► linear probe (CPU) ──► p(fake)
```

## Quick start

```bash
# 1. install (inside a virtual environment)
pip install -e ".[ml,dev]"        # plus PyTorch for your GPU — see docs/SETUP.md
python scripts/check_gpu.py        # should print your GPU name
pytest -q                          # 28 tests should pass

# 2. put images in data/images/  (see "Prepare the data")

# 3. turn images into features (GPU step, run once per version)
python scripts/extract_features.py --data data/images --out features/clean.npz
python scripts/extract_features.py --data data/images --out features/train_aug.npz --degrade random --seed 1
python scripts/extract_features.py --data data/images --out features/whatsapp.npz --degrade whatsapp --seed 2

# 4. experiments (CPU, seconds)
python scripts/run_experiment.py --features features/clean.npz --mode random        --out runs/e1_random
python scripts/run_experiment.py --features features/clean.npz --mode leave_one_out --out runs/e2_loo
python scripts/run_experiment.py --features features/clean.npz --test-features features/whatsapp.npz \
       --mode leave_one_out --out runs/e6_no_aug
python scripts/run_experiment.py --features features/clean.npz --extra-train features/train_aug.npz \
       --test-features features/whatsapp.npz --mode leave_one_out --out runs/e6_aug

# 5. final model + try it on any image
python scripts/run_experiment.py --features features/clean.npz --extra-train features/train_aug.npz \
       --mode random --out runs/final --save-model models/image_probe.joblib
python scripts/predict.py my_photo.jpg --model models/image_probe.joblib
```

Tip: add `--limit-per-source 50` to `extract_features.py` for a 2-minute trial run first.

## Prepare the data

```
data/images/
    real/              real photos (any sub-folders)
    fake/
        ldm/           one folder per AI generator
        glide/
        dalle/
```

Each folder name under `fake/` becomes a "generator" for the leave-one-out test,
so you need **at least 2 generators**. Starting dataset: the diffusion test set
from [UniversalFakeDetect](https://github.com/WisconsinAIVision/UniversalFakeDetect)
(download link in its README). Send the folder listing to Claude and a script
will be written to reorganise it into this layout.

## Project layout

| Path | What it does |
|---|---|
| `src/atlas_shield/data/folders.py` | Finds images, labels them, makes random and leave-one-generator-out splits |
| `src/atlas_shield/data/augment.py` | JPEG, blur, resize and WhatsApp-like degradations |
| `src/atlas_shield/image/features.py` | CLIP feature extraction and the `.npz` feature files |
| `src/atlas_shield/image/probe.py` | The linear probe (the part that is trained) |
| `src/atlas_shield/eval/metrics.py` | AUC, accuracy, EER, calibration error |
| `src/atlas_shield/experiments.py` | Runs the experiments, prevents data leakage |
| `scripts/` | Command-line entry points |
| `tests/` | 28 unit tests, run on every push by GitHub Actions |
| `docs/` | Setup guide, learning guide, experiment log |

## Results

Fill in `docs/EXPERIMENT_LOG.md` after every run. Do not copy numbers from
papers into it; only numbers from your own runs.
