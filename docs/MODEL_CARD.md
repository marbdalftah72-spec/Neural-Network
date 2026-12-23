# Model Card — Cracked vs Non-Cracked Surface Classification

> Scope of this card: it documents what this repository's models are for, what
> they were measured on, and where they must **not** be trusted. Figures below
> are the benchmark figures already recorded in `README.md`; rerun
> `NN_Cracked_Classification.ipynb` to reproduce them on your split/hardware.
> No new metric is claimed by this card.

## Model details

- **Task:** binary image-patch classification — Class 0 = intact, non-cracked
  concrete surface; Class 1 = cracked surface. Input patches are `227x227x3`.
- **Architectures compared on the same task** (so the comparison isolates the
  representation, not the data):
  1. Feedforward NN (MLP): Flatten -> Dense(512) -> Dense(128) -> Sigmoid
  2. Spatial BiLSTM: scan-lines as a sequence -> BiLSTM(128) -> Dense(64)
  3. Custom deep CNN: Conv-BN-ReLU x4 -> MaxPool -> Dropout(0.4) -> Dense
  4. MobileNetV2 (transfer learning): pretrained backbone -> linear head
- **Training choices recorded in the README:** dropout `p = 0.4`, AdamW
  (`weight_decay = 1e-4`), cosine-annealing learning-rate schedule.
- **Dataset:** Kaggle *Cracked vs Non-cracked Concrete Surface Dataset*
  (see README). Dataset licence and exact split must be checked on the
  dataset page before redistribution or commercial use.

## Intended use

- **Intended:** triage / prioritisation of concrete-surface inspection photos —
  sorting patches so a human inspector reviews the most likely-cracked
  surfaces first, and as a teaching benchmark comparing MLP, sequence, CNN
  and transfer-learning representations on one task.
- **Out of scope:** structural-safety certification, crack localisation,
  crack-width/depth measurement, segmentation, or any decision that replaces
  a qualified inspector. This is patch classification: it answers "does this
  patch contain a crack?", not where the crack is or how severe it is.

## Evaluation (as recorded in README.md)

| Architecture | ROC-AUC (recorded) |
|---|---:|
| Feedforward NN (MLP) | approx. 0.84 |
| Spatial BiLSTM | approx. 0.89 |
| Custom deep CNN | approx. 0.98 |
| MobileNetV2 (transfer learning) | approx. 0.99 |

README also records pretrained MobileNetV2 at >99.1% test accuracy,
converging within 5 epochs. Treat these as single-dataset benchmark figures,
not as field performance.

### How to read these numbers honestly

- **False negatives cost more than false alarms** in inspection: a missed
  crack is worse than an extra human review. Report and tune for recall /
  false-negative rate at a stated threshold, not accuracy alone.
- **Patch leakage can inflate scores.** If patches cropped from the same
  original photo/wall appear in both train and test, test accuracy is
  optimistic. A group-aware split (all patches from one source photo in one
  split only) is the correct check before quoting a headline number.
- **Resolution / source shift matters.** Performance can differ sharply
  between image sources or resolutions inside one dataset; report metrics
  per source/resolution, not only pooled.
- Always publish, alongside any accuracy: split sizes, class balance,
  precision, recall, F1, ROC-AUC, the decision threshold, and a confusion
  matrix — on the held-out test split only.

## Limitations and risks

- One public dataset; performance on other concrete, plaster, brick, painted
  or wet surfaces, other lighting, cameras, climates or crack types is not
  claimed and not tested here.
- Hairline cracks in wide-field photos, shadows, stains, formwork lines and
  surface texture can cause false negatives/positives.
- No calibration claim: a model score is a ranking signal for triage until
  probability calibration is measured on held-out data.
- Do not deploy for safety decisions without external validation on
  site-collected images and a human-in-the-loop review process.

## Reproducibility checklist

- [ ] Pin exact dependency versions (Python, PyTorch, Torchvision,
      scikit-learn, Pillow) — a fresh clone must install the same stack the
      notebook actually imports.
- [ ] Fix and record random seeds; record hardware and training time.
- [ ] Save the split manifest (which files are train/val/test) with the run.
- [ ] Save per-model `final_metrics.json` + confusion matrix + ROC curve
      under `results/<model>/`, produced by the evaluation code, not typed
      by hand.
- [ ] Keep exploratory notebooks separate from reusable code in `src/`;
      move stable training/evaluation logic into importable modules with
      tests in `tests/`.

## Ethical considerations

Automated crack triage can reduce inspection cost and help prioritise
maintenance, but a false "non-cracked" output must never be presented as a
guarantee that a structure is safe. Keep a qualified human responsible for
structural decisions.
