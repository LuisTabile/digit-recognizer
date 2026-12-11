"""Shared synthetic competition data for unit and integration tests."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from digit_recognizer.validation import PIXEL_COLUMNS


@pytest.fixture
def synthetic_frames() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return balanced synthetic training rows, test images, and submission template."""
    generator = np.random.default_rng(7)
    labels = np.repeat(np.arange(10, dtype=np.int64), 20)
    train_pixels = generator.integers(0, 256, size=(len(labels), 784), dtype=np.uint8)
    test_pixels = generator.integers(0, 256, size=(12, 784), dtype=np.uint8)
    train = pd.DataFrame(train_pixels, columns=PIXEL_COLUMNS)
    train.insert(0, "label", labels)
    test = pd.DataFrame(test_pixels, columns=PIXEL_COLUMNS)
    sample = pd.DataFrame({"ImageId": np.arange(1, 13), "Label": np.zeros(12, dtype=int)})
    return train, test, sample
