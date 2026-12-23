"""Dependency-free helpers for the RNN/LSTM crack classification notebook.

The notebook (``RNN_LSTM_Crack_Classification.ipynb``) treats each
64x64 RGB image as a sequence of 64 rows, where every row carries
64 pixels x 3 channels = 192 features, giving an input shape of
``(batch, 64, 192)``.  These helpers capture the checks and small
calculations around that setup as pure Python so they can be tested
without PyTorch, a GPU, or the dataset:

- expected sequence shape for a given image size
- verification of the official train/val/test split counts
- positive-class weight for the imbalanced BCE loss
- a compact, deterministic metrics summary line for reports
"""

from __future__ import annotations

from collections.abc import Mapping

# Official split of the 94,479-image dataset, as asserted in the notebook.
OFFICIAL_SPLIT_COUNTS = {"train": 66114, "val": 14055, "test": 14310}


def sequence_shape(image_size: int = 64, channels: int = 3) -> tuple[int, int]:
    """Return (sequence_length, features_per_step) for one image.

    Each image row becomes one time step, so a square RGB image of side
    ``image_size`` yields ``image_size`` steps of
    ``image_size * channels`` features.
    """
    if image_size <= 0:
        raise ValueError("image_size must be positive")
    if channels <= 0:
        raise ValueError("channels must be positive")
    return image_size, image_size * channels


def verify_split_counts(
    counts: Mapping[str, int],
    expected: Mapping[str, int] = OFFICIAL_SPLIT_COUNTS,
) -> dict[str, int]:
    """Return the counts unchanged, or raise ValueError on any mismatch.

    Extra or missing split names are treated as a mismatch, so a
    silently renamed split cannot slip through.
    """
    actual = dict(counts)
    if actual != dict(expected):
        raise ValueError(
            f"split mismatch: got {actual}, expected {dict(expected)}"
        )
    return actual


def positive_class_weight(negative_count: int, positive_count: int) -> float:
    """BCE ``pos_weight`` for imbalanced binary training data.

    For the notebook's training split (46,448 negative / 19,666
    positive) this returns about 2.362.
    """
    if negative_count <= 0 or positive_count <= 0:
        raise ValueError("class counts must be positive")
    return negative_count / positive_count


def format_metrics_summary(model_name: str, metrics: Mapping[str, float]) -> str:
    """Format the headline metrics as one deterministic report line.

    Keys are emitted in a fixed order; missing keys are skipped so the
    same helper works for validation and final-test summaries.
    """
    order = ("accuracy", "precision", "recall", "f1", "roc_auc", "ap")
    parts = [
        f"{key}={metrics[key]:.4f}" for key in order if key in metrics
    ]
    if not parts:
        raise ValueError("no known metric keys supplied")
    return f"{model_name}: " + " ".join(parts)
