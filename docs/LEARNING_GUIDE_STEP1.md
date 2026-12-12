# Learning guide — Step 1 (image detector)

Read this with the code open. If you can explain every section below in your
own words, you can defend Step 1 in front of any professor.

---

## 1. The big idea in one paragraph

We never train a big network. We take **CLIP**, a model that already learned
what images look like from hundreds of millions of image–text pairs, and use
it frozen to turn each image into 768 numbers. Then we train a tiny
**logistic regression** to separate real from fake using those numbers.
Ojha et al. (CVPR 2023) showed this generalizes much better to *unseen*
generators than training a CNN on real-vs-fake directly, because a CNN learns
the fingerprint of the training generator and then calls everything else "real".

## 2. The pipeline, file by file

| Step | File | What happens | Concept to know |
|---|---|---|---|
| Find data | `data/folders.py` → `scan` | Walk `real/` and `fake/<gen>/`, label 0/1 | Labels, dataset structure |
| Split | `split_random`, `split_leave_one_out` | Decide which images train and which test | Train/test split, leakage |
| Damage images | `data/augment.py` | JPEG, blur, resize, WhatsApp-like | Data augmentation, robustness |
| Features | `image/features.py` | CLIP turns each image into a unit-length vector | Transfer learning, frozen backbone |
| Train | `image/probe.py` | Logistic regression on the vectors | Linear probe, regularisation (C) |
| Evaluate | `eval/metrics.py` | AUC, accuracy, EER, ECE | Metrics, thresholds, calibration |
| Experiments | `experiments.py` | Random split vs. leave-one-out, robustness | Generalization |

## 3. Concepts you must be able to explain

**Feature vector.** A list of numbers that describes an image. Similar images
get similar vectors. We normalise them to length 1 so only the direction matters.

**Frozen model.** We only run CLIP forward; its weights never change. That is
why feature extraction needs no training and why we can cache the results.

**Linear probe / logistic regression.** Computes `p(fake) = sigmoid(w · x + b)`.
Training finds `w` and `b`. `C` controls regularisation: small `C` keeps the
weights small (simpler model, less overfitting).

**Data leakage.** When information from the test set sneaks into training, the
score looks great but means nothing. Two places we prevent it:
1. `split_leave_one_out` puts each real image in train *or* test, never both.
2. `run_split` only adds augmented copies of images that are in the training
   split (test `test_extra_train_only_uses_training_images` checks this).

**Leave-one-generator-out.** For each generator G: train on all the others,
test on G. This simulates a criminal using a brand-new AI tool. The mean AUC
across G is our main number for research question 1.

**AUC.** Pick a random fake and a random real image: AUC is the chance the
model gives the fake a higher score. 0.5 = guessing, 1.0 = perfect. It does
not depend on a threshold, which is why it is the headline metric.

**EER.** The error rate at the threshold where false alarms equal misses.

**ECE (calibration).** When the model says "90% fake", is it right 90% of the
time? A badly calibrated model is dangerous because people trust confident
answers. This is why `predict.py` has a NOT SURE zone.

**Why degrade images?** Fakes in Morocco travel through WhatsApp and TikTok,
which shrink and re-compress them and wipe out the tiny traces detectors rely
on. Training with degraded copies teaches the model to rely on traces that
survive.

## 4. Questions a professor will ask (practice answering out loud)

1. Why not train a CNN from scratch? *(data size, generalization, compute)*
2. Why is the backbone frozen? What would change with fine-tuning or LoRA?
3. What is your test set, and how do you know nothing leaked from training?
4. Your random-split AUC is 0.99 but leave-one-out is 0.80. What does that mean?
5. Why AUC and not only accuracy?
6. What happens to your detector after WhatsApp compression? Show the numbers.
7. What does the NOT SURE zone do, and how would you choose its limits properly?
8. What are the limits of this detector? *(only whole-image AI generation, not
   local edits — that is the TruFor expert's job in the next step)*

## 5. Exercises — do these yourself (they make the project yours)

1. Run E2 with `--C 0.01`, `0.1`, `1`, `10`. Plot mean AUC against C. Which wins, and why?
2. Add a new degradation `screenshot` to `augment.py` (resize to a phone width,
   then PNG). Write a test for it in `tests/test_augment.py`.
3. Use `--limit-per-source 50, 200, 1000`. How does AUC change with more data?
4. Take 20 of your own phone photos and 20 images you generate yourself with
   any free AI image tool. Put them in a new folder and test the final model.
   This is the first piece of your in-the-wild test set.
5. Write each result in `docs/EXPERIMENT_LOG.md` with 2 sentences of explanation.
