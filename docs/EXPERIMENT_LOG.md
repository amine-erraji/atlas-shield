# Experiment log

One entry per run. This becomes the results chapter of the capstone report.
Only write numbers from your own runs.

## 2026-11-28: first full set of experiments (E1, E2, E6, final model)

- **Data:** GenImage subset, 3,100 images: 1,000 real + 300 per generator × 7 (ADM, BigGAN, GLIDE,
  Midjourney, SD 1.5, VQDM, Wukong). Leave-one-out test per generator: 500 images (300 fake, 200 real).
- **Machine:** Kaggle Tesla T4 (CLIP ViT-L/14 feature extraction); probe trained on CPU.
- **Features:** `features/clean.npz`, `features/whatsapp.npz` (degrade=whatsapp, seed 2),
  `features/train_aug.npz` (degrade=random, seed 1).
- **Probe:** logistic regression, C = 1.0, test fraction 0.2.
- **Raw results:** `runs/` (results.md + results.json per run); seed repeats in `runs/seeds/`.

### E1: random split (all generators seen in training)
| n test | AUC | Accuracy @0.5 | EER | ECE |
|---|---|---|---|---|
| 620 | 0.9816 | 0.9323 | 0.061 | 0.094 |

### E2: leave-one-generator-out, clean (3 seeds)
| Held-out generator | AUC (mean of 3 seeds) | Accuracy @0.5 |
|---|---|---|
| ADM | 0.990 | 0.951 |
| BigGAN | 0.998 | 0.979 |
| GLIDE | 0.975 | 0.907 |
| Midjourney | 0.989 | 0.953 |
| SD 1.5 | 0.884 | 0.740 |
| VQDM | 0.907 | 0.734 |
| Wukong | 0.991 | 0.952 |
| **Mean** | **0.962 ± 0.003** | **0.888 ± 0.004** |

Seed 0 EER thresholds: SD 1.5 = 0.257, VQDM = 0.277 (others 0.40–0.63).

### E6: robustness to WhatsApp-like compression (leave-one-out, test on degraded images, 3 seeds)
| Run | Training | AUC | Accuracy @0.5 | EER |
|---|---|---|---|---|
| E6a | clean only (2,600 rows) | 0.973 ± 0.002 | 0.901 ± 0.002 | 0.074 |
| E6c control | 5,200 rows, no degradation | 0.976 ± 0.002 | 0.901 ± 0.004 | 0.069 |
| E6b | clean + degraded copies (5,200 rows) | 0.985 ± 0.002 | 0.929 ± 0.004 | 0.054 |

Per generator, AUC E6a → E6b: ADM 0.986 → 0.995, BigGAN 0.987 → 0.993, GLIDE 0.969 → 0.988,
Midjourney 0.994 → 0.995, SD 1.5 0.925 → 0.943, VQDM 0.956 → 0.980, Wukong 0.996 → 0.998.

### Final model (`models/image_probe.joblib`, used by the demo)
Random split, trained on clean + degraded (4,960 rows): AUC 0.9836, accuracy 0.9226, EER 0.071, ECE 0.069.

### What I see
- The probe generalises to most unseen generators; SD 1.5 and VQDM are the weak spots.
- For unseen generators the fakes get lower scores, so the 0.5 threshold misses many of them
  (accuracy 74% while AUC is 0.88). Threshold choice / calibration matters.
- Training with degraded copies beats the same-size control, so the gain comes from augmentation.
- **Open question:** E6a (WhatsApp-like test) scores higher than E2 (clean test), 0.973 vs 0.962.
  Check whether the WhatsApp resize/recompress makes real and fake images more different, or whether the
  two feature files differ in another way.

### Next
- Calibrate the threshold (e.g. pick it on validation data, or temperature scaling) and re-measure accuracy.
- Test on a second dataset with newer generators (Tiny-GenImage / modern phone photos).
