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

### Model v2 (`models/probe_weights_v2.npz`, used by the demo on 2026-12-14, replaced by v3)
Trained on all rows: GenImage clean + degraded copies (4,960) + all OpenFake (4,475). It has no held-out
score of its own on OpenFake (it saw all of it); E8 is the honest estimate of its behaviour.

## 2026-12-14: E9, training on OpenFake's train split (fair cross-generator test)

- **New training data:** OpenFake `core` **train** split, streamed with `--shuffle`, `--per-generator 100`,
  `--real-per-source 400`: 800 real (LAION 400, Pexels 400) and 5,795 fakes from 63 generators
  (e.g. dalle-3, midjourney-6, imagen-3/4, flux-1.1-pro, flux.1-dev, gpt-image-1, seedream-v4, sd-3.5, sdxl variants,
  grok, qwen-image, wan-video-2.2). **No generator overlaps** with the 20 test generators.
- **E9:** train = GenImage clean (+ degraded copies) + OpenFake-train; test = the OpenFake test sample from E7.

| | E7: GenImage only | E9: + OpenFake train |
|---|---|---|
| AUC, all 4,475 test images | 0.925 | **0.959** |
| AUC, mean over 20 generators | 0.925 | 0.959 |
| Fakes caught @0.5 | 97.3% | 91.4% |
| Real photos called fake @0.5 | 31.5% | **13.8%** |
| ... ImageNet | 5.8% | 3.6% |
| ... DOCCI (not in any training data) | 83.0% | 34.3% |
| Calibrated threshold | 0.42 | 0.57 |

Weakest generators in E9: recraft-v3 (AUC 0.880), ideogram-2.0 (0.894), aurora (0.914), halfmoon (0.913).
Strongest: illustrious (0.998), wan-video-2.5 (0.995), seedream-v5.0 (0.990), gpt-image-1.5 (0.989).

### What I see
- With more real-photo sources and 63 extra generators, false alarms on real photos fall from 31.5% to 13.8%
  on completely unseen generators and real sources, and AUC rises from 0.925 to 0.959.
- Trade-off: fewer fakes caught at 0.5 (97.3% → 91.4%). The detector became more careful about saying "fake".
- DOCCI is still the hardest real source (34% false alarms) because no DOCCI-like photos were in training here.

### Model v3 (`models/probe_weights_v3.npz`, used by the demo from 2026-12-14)
Trained on all rows: GenImage (3,100 + degraded copies), OpenFake train (6,595) and OpenFake test sample (4,475):
about 14,200 images, 90 generators, 4 real-photo sources (ImageNet, DOCCI, LAION, Pexels). No held-out score of
its own; E9 is the honest estimate for generators and real sources it has not seen.

## 2026-12-16: E10, three answers (REAL / AI-EDITED / AI-GENERATED)

- **New data:** OpenFake `supplement_edit` (instruction-guided edits of COCO/YFCC photos), streamed:
  900 AI-edited images from 6 edit models (150 each) + their 898 real originals. Edit families: human appearance,
  scene context, semantic falsification, text/symbols, object/subject (e.g. "replace the black cap with a white
  cap", "remove the 123RF watermark"). Mostly **local** edits.
- **Ordinary edits:** `photo_edit` (2–4 of: brightness, contrast, saturation, tint, sharpen, vignette, crop,
  caption bar, mirror, autocontrast, then JPEG 75–95). Edited copies keep their label.
- **Training:** GenImage clean + OpenFake train + 4 edit models (FLUX.2 klein base 4B/9B, LongCat, LongCat Turbo)
  + degraded/edited copies: 15,253 rows (4,058 real, 1,200 AI-edited, 9,995 AI-generated).
  3-class logistic regression on CLIP ViT-L/14 features, balanced class weights.
- **Test:** 2 edit models never trained on (Qwen-Image-Edit-2511, FLUX.2 klein 9B), OpenFake test sample,
  and the same OpenFake test images with ordinary edits.

| Test group | n | → REAL | → AI-EDITED | → AI-GENERATED |
|---|---|---|---|---|
| OpenFake real photos | 1500 | **0.785** | 0.113 | 0.102 |
| OpenFake real photos, ordinary edits | 1500 | **0.738** | 0.185 | 0.077 |
| OpenFake AI-generated (20 unseen generators) | 2975 | 0.071 | 0.114 | **0.815** |
| OpenFake AI-generated, ordinary edits | 2975 | 0.078 | 0.227 | **0.695** |
| AI-edited, unseen edit tools | 300 | 0.260 | **0.653** | 0.087 |
| ... their real originals | 269 | 0.249 | 0.695 | 0.056 |

### What I see
- **Ordinary edits mostly stay REAL** (78.5% → 73.8%): the photo_edit augmentation works.
- **AI-EDITED does not work with whole-image features.** The real originals are called AI-edited *more often*
  (69.5%) than the AI edits themselves (65.3%). The class learned "looks like a COCO/Flickr photo", not the edit.
- **Why:** in CLIP space an edited image and its original are almost the same point: median cosine similarity
  **0.951** (10th percentile 0.842), versus 0.458 for two unrelated real photos. One global embedding of a
  224×224 view cannot show a local change.
- Not deployed: the demo keeps the 2-class v3 model.

### Next
- Region-level analysis: CLIP features of a grid of tiles per image; an edit should appear as tiles that disagree
  with the rest. This also produces the heatmap for the demo.
