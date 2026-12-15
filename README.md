# Atlas Shield — Step 1: AI-generated image detector

Detects whether an image is a real photo or made by an AI generator, and tests
whether it still works on generators it **never saw** during training
(research question 1 of the capstone).

**Results:** AUC **0.962** on unseen generators and **0.985** on WhatsApp-compressed images (GenImage). On 20 modern 2025–2026 generators (OpenFake: GPT-image-2, Nano Banana Pro, Midjourney 7, Sora 2, Veo 3 ...) training on 63 other modern generators and more varied real photos raised AUC from 0.925 to 0.959 and cut false alarms on real photos from 31.5% to 13.8% (see [Results](#results)).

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

Data: 3,100 images from a GenImage subset: 1,000 real photos and 300 images from each of
7 generators (ADM, BigGAN, GLIDE, Midjourney, Stable Diffusion 1.5, VQDM, Wukong).
Features: frozen CLIP ViT-L/14, extracted on a Kaggle Tesla T4. Every leave-one-out number is the
mean over 3 random seeds (± standard deviation). Full numbers: `docs/EXPERIMENT_LOG.md`.

**Main result: on generators it never saw in training, the detector reaches AUC 0.962 ± 0.003.**

| Experiment | Test images | AUC | Accuracy @0.5 | EER |
|---|---|---|---|---|
| E1 random split (all generators seen) | clean | 0.982 | 0.932 | 0.061 |
| E2 leave-one-generator-out | clean | 0.962 ± 0.003 | 0.888 ± 0.004 | 0.091 |
| E6a leave-one-out, trained on clean only | WhatsApp-like | 0.973 ± 0.002 | 0.901 ± 0.002 | 0.074 |
| E6c control: 5,200 training rows, no degradation | WhatsApp-like | 0.976 ± 0.002 | 0.901 ± 0.004 | 0.069 |
| E6b leave-one-out, trained with degraded copies | WhatsApp-like | **0.985 ± 0.002** | **0.929 ± 0.004** | **0.054** |

AUC on each unseen generator (E2, clean test):

| ADM | BigGAN | GLIDE | Midjourney | SD 1.5 | VQDM | Wukong |
|---|---|---|---|---|---|---|
| 0.990 | 0.998 | 0.975 | 0.989 | **0.884** | **0.907** | 0.991 |

What this shows:
- **Generalisation works, with weak spots.** Five unseen generators score AUC ≥ 0.975. Stable Diffusion 1.5
  and VQDM are the hardest (AUC 0.88–0.91, accuracy about 74%).
- **The 0.5 threshold is too high for unseen generators.** On SD 1.5 the best threshold (at the EER) is
  0.26, so many fakes get "real". Accuracy is lower than AUC for this reason; calibration is the next step.
- **Training on degraded copies helps.** On WhatsApp-like test images, AUC rises from 0.976 (control) to
  0.985 and accuracy from 90.1% to 92.9%. The control has the same amount of training data, so the gain
  comes from the degradation, not from more rows. VQDM improves most (0.956 → 0.980).

The model used by the demo (`runs/final`, trained with augmentation on a random 80% split) scores
AUC 0.984 and accuracy 92.3% on the held-out 20%.

### Modern generators (OpenFake, E7–E8)

Tested on 4,475 OpenFake images: 1,500 real photos (ImageNet and DOCCI) and 2,975 fakes from 20 generators
released 2025–2026, none of which the GenImage model ever saw.

| | E7: GenImage only | E8: + half of OpenFake test (other half tested, 3 seeds) | E9: + OpenFake train (63 other generators) |
|---|---|---|---|
| AUC | 0.925 | **0.991** | 0.959 |
| Fakes caught | 97.3% | 98.5% | 91.4% |
| Real photos called fake | 31.5% | **9.9%** | 13.8% |
| ... modern camera photos (DOCCI) | 83.0% | 19.3% | 34.3% |

E8 trains on DOCCI photos and on generators from the same 2025–2026 set; E9 is the stricter test: no test
generator and no DOCCI photo is in its training data.

The GenImage model's mistakes were false alarms on real photos that do not look like ImageNet (all its
training reals were ImageNet): a dataset bias. More varied real photos fix most of it. The demo uses
model v3: about 14,200 images, 90 generators and 4 real-photo sources.

**Limits:** 3,100 images, older generators (2021–2023), 224×224 views. Not yet tested on modern phone
photos, newer generators or edited real photos.
