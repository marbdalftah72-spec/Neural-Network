# RNN / LSTM crack classification guide

`RNN_LSTM_Crack_Classification.ipynb` classifies cracked vs non-cracked
surface images by reading each image as a sequence: a 64x64 RGB image
becomes 64 time steps (one per row), each step carrying
64 pixels x 3 channels = 192 features, for an input shape of
`(batch, 64, 192)`.

## Architecture

- Input projection: linear layer, layer normalisation, GELU
- Two-layer bidirectional LSTM (a GRU variant is also trained)
- Mean + max pooling over time steps
- MLP classification head with dropout
- Training: AdamW, cosine learning-rate schedule, automatic mixed
  precision, gradient clipping, early stopping on validation average
  precision
- Class imbalance (46,448 negative / 19,666 positive in training) is
  handled with a positive-class weight in the BCE loss

## Data discipline

- Official split of 94,479 images: train 66,114 / validation 14,055 /
  test 14,310, asserted in the notebook before training
- Normalisation statistics come from the training split only
- The final test split is evaluated once per model; the operating
  threshold stays at 0.5, and any validation-calibrated threshold is
  reported separately and labelled as such

## Documented results

From the original training run recorded in the notebook header
(Google Colab, Tesla T4, 2026-12-11):

| Model | Accuracy | F1 | ROC-AUC |
| --- | --- | --- | --- |
| LSTM | 0.9138 | 0.8456 | 0.9448 |
| GRU | 0.9133 | 0.8467 | 0.9452 |

Re-running the notebook can shift these numbers slightly because of GPU
training randomness; the seed (2026) is fixed and documented in the
config cell.

## Supporting utilities

`src/crack_sequence_utils.py` holds the dependency-free checks around
the notebook (sequence shape, split-count verification, positive-class
weight, metrics summary formatting) with unit tests in
`tests/test_crack_sequence_utils.py`:

```bash
python -m unittest discover -s tests -v
```

## Outputs

A full run writes checkpoints, per-epoch histories, training curves,
test metrics JSON, test predictions CSV and ROC/PR curves into
`rnn_outputs/`, then archives them as `rnn_results.zip`.
