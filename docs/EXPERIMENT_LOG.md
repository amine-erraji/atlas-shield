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

### Next (from 2026-11-28)
- Calibrate the threshold (e.g. pick it on validation data, or temperature scaling) and re-measure accuracy.
- Test on a second dataset with newer generators (Tiny-GenImage / modern phone photos).

## 2026-12-14: E7 and E8, modern generators (OpenFake)

- **Data:** OpenFake (ComplexDataLab, `core` config, **test** split, CC-BY-NC-4.0), streamed sample:
  1,500 real (1,001 ImageNet + 499 DOCCI) and 2,975 fake from 20 generators (150 each, halfmoon 125):
  aurora, ernie-image, ernie-image-turbo, flux.2-klein-9b, frames, gpt-image-1.5, gpt-image-2, halfmoon,
  ideogram-2.0, illustrious, lumina, midjourney-7, nano-banana-pro, recraft-v2, recraft-v3, seedream-v5.0,
  sora-2, veo-3, wan-video-2.5, z-image-turbo. All saved as JPEG q95, shorter side <= 512 px.
- **Machine:** Kaggle Tesla T4. **Commands:** `scripts/download_openfake.py`, `scripts/extract_features.py`,
  `scripts/cross_dataset.py` (modes `cross`, `mixed`; seeds 0, 1, 2).
- **Threshold:** EER threshold on a 20% calibration slice of the training data (never the test set).

### E7: trained on GenImage only, tested on OpenFake
| | Value |
|---|---|
| AUC, all 4,475 images | 0.925 |
| AUC, mean over 20 generators | 0.925 (lowest: sora-2 0.876, aurora 0.877, gpt-image-2 0.886) |
| Fakes caught @0.5 | 97.3% |
| Real photos called fake @0.5 | **31.5%** |
| ... ImageNet real photos | 5.8% |
| ... DOCCI real photos | **83.0%** |

### E8: half of the OpenFake generators + half of its real photos added to training (3 seeds)
Tested only on the other 10 generators and the other half of the real photos.

| Mean of 3 seeds | Before (GenImage only) | After |
|---|---|---|
| AUC, mean over the 10 test generators | 0.927 | **0.991** |
| Accuracy @cal, mean over generators | 0.691 | **0.915** |
| Fakes caught @cal | 98.8% | 98.5% |
| Real photos called fake @cal | 36.9% | **9.9%** |
| ... ImageNet / DOCCI real photos | n/a | 5.3% / 19.3% |

### What I see
- The detector still **catches modern fakes** (97–99%), even from 2025–2026 tools it never saw.
- Its errors are **false alarms on real photos that do not look like ImageNet**: 83% of DOCCI camera photos
  were called fake. All training reals were ImageNet, so the probe partly learned "ImageNet-looking = real".
  This is a dataset bias (shortcut), not a failure to see AI traces.
- Adding varied real photos and some modern generators fixes most of it: false alarms 37% → 10%, while
  fake detection stays at about 98.5%. Training on some modern generators also helps on other, unseen ones.
- DOCCI false alarms are still 19% after E8: the next step is **more varied real photos** (phone photos,
  WhatsApp-forwarded photos, DOCCI, Pexels), not more fakes.

### Model v2 (`models/probe_weights_v2.npz`, used by the demo from 2026-12-14)
Trained on all rows: GenImage clean + degraded copies (4,960) + all OpenFake (4,475). It has no held-out
score of its own on OpenFake (it saw all of it); E8 is the honest estimate of its behaviour.
