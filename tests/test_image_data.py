"""Tests for loading official-format CSVs and preparing image tensors."""

import numpy as np
import pytest

from digit_recognizer.image_data import (
    DigitImageDataset,
    load_competition_data,
    normalize_pixel_matrix,
)


def test_load_competition_data_returns_compact_arrays(tmp_path, synthetic_frames):
    train, test, sample = synthetic_frames
    train_path = tmp_path / "train.csv"
    test_path = tmp_path / "test.csv"
    sample_path = tmp_path / "sample_submission.csv"
    train.to_csv(train_path, index=False)
    test.to_csv(test_path, index=False)
    sample.to_csv(sample_path, index=False)

    data = load_competition_data(train_path, test_path, sample_path)

    assert data.train_pixels.shape == (200, 784)
    assert data.train_pixels.dtype == np.uint8
    assert data.train_labels.shape == (200,)
    assert data.test_pixels.shape == (12, 784)
    assert data.test_ids.tolist() == list(range(1, 13))


def test_dataset_converts_flat_pixels_to_normalized_images():
    pixels = np.full((2, 784), 255, dtype=np.uint8)
    labels = np.array([3, 7], dtype=np.int64)
    dataset = DigitImageDataset(pixels, labels)

    image, label = dataset[0]
    assert image.shape == (1, 28, 28)
    assert image.dtype.is_floating_point
    assert image.min().item() == 1.0
    assert label.item() == 3
    assert len(dataset) == 2


def test_pixel_normalization_preserves_row_order_and_shape():
    pixels = np.array([[0] * 784, [255] * 784], dtype=np.uint8)
    normalized = normalize_pixel_matrix(pixels)
    assert normalized.shape == (2, 784)
    assert normalized.dtype == np.float32
    assert normalized[0].max() == 0.0
    assert normalized[1].min() == 1.0


def test_image_dataset_rejects_wrong_pixel_count():
    with pytest.raises(ValueError, match="exactly 784"):
        DigitImageDataset(np.zeros((3, 783), dtype=np.uint8))


def test_image_dataset_rejects_label_count_mismatch():
    with pytest.raises(ValueError, match="one value for each image"):
        DigitImageDataset(np.zeros((2, 784), dtype=np.uint8), np.array([1]))
