"""Tests for competition input and output contracts."""

import pandas as pd
import pytest

from digit_recognizer.validation import (
    validate_sample_submission,
    validate_submission,
    validate_test_data,
    validate_training_data,
)


def test_valid_competition_tables_pass(synthetic_frames):
    train, test, sample = synthetic_frames
    validate_training_data(train)
    validate_test_data(test)
    validate_sample_submission(sample, expected_rows=len(test))
    validate_submission(sample, expected_rows=len(test))


def test_training_schema_requires_exact_pixel_order(synthetic_frames):
    train, _, _ = synthetic_frames
    reordered = train[train.columns[::-1]]
    with pytest.raises(ValueError, match="schema and order"):
        validate_training_data(reordered)


def test_training_data_requires_all_ten_classes(synthetic_frames):
    train, _, _ = synthetic_frames
    train.loc[train["label"] == 9, "label"] = 8
    with pytest.raises(ValueError, match="all ten digit classes"):
        validate_training_data(train)


def test_pixel_values_must_be_in_range(synthetic_frames):
    _, test, _ = synthetic_frames
    test = test.astype("int16")
    test.loc[0, "pixel0"] = 256
    with pytest.raises(ValueError, match="range 0 through 255"):
        validate_test_data(test)


def test_missing_pixels_are_rejected(synthetic_frames):
    _, test, _ = synthetic_frames
    test.loc[0, "pixel0"] = pd.NA
    with pytest.raises(ValueError, match="missing values"):
        validate_test_data(test)


def test_submission_requires_sequential_image_ids(synthetic_frames):
    _, _, sample = synthetic_frames
    sample.loc[1, "ImageId"] = 100
    with pytest.raises(ValueError, match="sequential from 1"):
        validate_submission(sample, expected_rows=len(sample))


def test_submission_rejects_labels_outside_digit_range(synthetic_frames):
    _, _, sample = synthetic_frames
    sample.loc[0, "Label"] = 10
    with pytest.raises(ValueError, match="range 0 through 9"):
        validate_submission(sample, expected_rows=len(sample))


def test_sample_submission_requires_expected_row_count(synthetic_frames):
    _, _, sample = synthetic_frames
    with pytest.raises(ValueError, match="Expected 11 sample submission rows"):
        validate_sample_submission(sample, expected_rows=len(sample) - 1)
