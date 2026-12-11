"""Competition-file loading and pixel-to-image dataset preparation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from digit_recognizer.validation import (
    PIXEL_COLUMNS,
    validate_sample_submission,
    validate_test_data,
    validate_training_data,
)


@dataclass(frozen=True)
class CompetitionData:
    """Validated arrays loaded from the official competition CSV files."""

    train_pixels: np.ndarray
    train_labels: np.ndarray
    test_pixels: np.ndarray
    test_ids: np.ndarray


def load_competition_data(
    train_path: Path, test_path: Path, sample_submission_path: Path
) -> CompetitionData:
    """Load and validate the training, test, and sample submission CSV files."""
    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)
    sample = pd.read_csv(sample_submission_path)
    validate_training_data(train)
    validate_test_data(test)
    validate_sample_submission(sample, expected_rows=len(test))
    return CompetitionData(
        train_pixels=train[PIXEL_COLUMNS].to_numpy(dtype=np.uint8, copy=True),
        train_labels=train["label"].to_numpy(dtype=np.int64, copy=True),
        test_pixels=test[PIXEL_COLUMNS].to_numpy(dtype=np.uint8, copy=True),
        test_ids=sample["ImageId"].to_numpy(dtype=np.int64, copy=True),
    )


class DigitImageDataset(Dataset):
    """Convert flattened pixel rows into normalized PyTorch image tensors."""

    def __init__(self, pixels: np.ndarray, labels: np.ndarray | None = None) -> None:
        pixel_array = np.asarray(pixels)
        if pixel_array.ndim != 2 or pixel_array.shape[1] != 784:
            raise ValueError("Digit image data must have exactly 784 flattened pixel columns.")
        if not np.issubdtype(pixel_array.dtype, np.number):
            raise TypeError("Pixel values must be numeric.")
        if not np.isfinite(pixel_array).all():
            raise ValueError("Pixel values must be finite.")
        if np.any(pixel_array < 0) or np.any(pixel_array > 255):
            raise ValueError("Pixel values must be in the range 0 through 255.")
        images = pixel_array.astype(np.float32, copy=False).reshape(-1, 1, 28, 28) / 255.0
        self.images = torch.from_numpy(np.ascontiguousarray(images))
        self.labels: torch.Tensor | None = None
        if labels is not None:
            label_array = np.asarray(labels)
            if label_array.ndim != 1 or len(label_array) != len(images):
                raise ValueError("Labels must contain one value for each image.")
            if not np.issubdtype(label_array.dtype, np.integer):
                raise TypeError("Digit labels must be integers.")
            if np.any(label_array < 0) or np.any(label_array > 9):
                raise ValueError("Digit labels must be in the range 0 through 9.")
            self.labels = torch.from_numpy(label_array.astype(np.int64, copy=False))

    def __len__(self) -> int:
        """Return the number of image rows."""
        return len(self.images)

    def __getitem__(self, index: int):
        """Return one normalized image, paired with its label when available."""
        if self.labels is None:
            return self.images[index]
        return self.images[index], self.labels[index]


def normalize_pixel_matrix(pixels: np.ndarray) -> np.ndarray:
    """Return flattened pixel rows as float32 values in the range 0 to 1."""
    pixel_array = np.asarray(pixels)
    if pixel_array.ndim != 2 or pixel_array.shape[1] != 784:
        raise ValueError("Digit image data must have exactly 784 flattened pixel columns.")
    if not np.issubdtype(pixel_array.dtype, np.number):
        raise TypeError("Pixel values must be numeric.")
    if not np.isfinite(pixel_array).all():
        raise ValueError("Pixel values must be finite.")
    if np.any(pixel_array < 0) or np.any(pixel_array > 255):
        raise ValueError("Pixel values must be in the range 0 through 255.")
    return pixel_array.astype(np.float32, copy=False) / 255.0
