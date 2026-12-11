"""Input and prediction-file validation for the Kaggle competition contract."""

from __future__ import annotations

import numpy as np
import pandas as pd
from pandas.api.types import is_integer_dtype, is_numeric_dtype

PIXEL_COLUMNS = [f"pixel{index}" for index in range(784)]
TRAIN_COLUMNS = ["label", *PIXEL_COLUMNS]
SUBMISSION_COLUMNS = ["ImageId", "Label"]


def validate_training_data(frame: pd.DataFrame) -> None:
    """Validate the labeled training table and its 28 by 28 pixel matrix."""
    _validate_columns(frame, TRAIN_COLUMNS, "training")
    _validate_nonempty(frame, "Training data")
    labels = frame["label"]
    if labels.isna().any() or not is_integer_dtype(labels.dtype):
        raise ValueError("Training labels must be non-null integers from 0 through 9.")
    if not labels.between(0, 9).all():
        raise ValueError("Training labels must be in the range 0 through 9.")
    if labels.nunique() != 10:
        raise ValueError("Training data must contain all ten digit classes.")
    _validate_pixels(frame[PIXEL_COLUMNS], "Training pixels")


def validate_test_data(frame: pd.DataFrame) -> None:
    """Validate the unlabeled test table and its pixel columns."""
    _validate_columns(frame, PIXEL_COLUMNS, "test")
    _validate_nonempty(frame, "Test data")
    _validate_pixels(frame[PIXEL_COLUMNS], "Test pixels")


def validate_sample_submission(frame: pd.DataFrame, expected_rows: int) -> None:
    """Validate the example submission schema and sequential image IDs."""
    _validate_columns(frame, SUBMISSION_COLUMNS, "sample submission")
    if len(frame) != expected_rows:
        raise ValueError(
            f"Expected {expected_rows} sample submission rows; found {len(frame)}."
        )
    expected_ids = np.arange(1, expected_rows + 1, dtype="int64")
    if not is_integer_dtype(frame["ImageId"].dtype):
        raise ValueError("Sample submission ImageId values must be integers.")
    if not np.array_equal(frame["ImageId"].to_numpy(), expected_ids):
        raise ValueError("Sample submission ImageId values must be sequential from 1.")
    if not is_integer_dtype(frame["Label"].dtype) or not frame["Label"].between(0, 9).all():
        raise ValueError("Sample submission labels must be integers from 0 through 9.")


def validate_submission(frame: pd.DataFrame, expected_rows: int) -> None:
    """Check exact output columns, image order, and the digit label range."""
    _validate_columns(frame, SUBMISSION_COLUMNS, "submission")
    if len(frame) != expected_rows:
        raise ValueError(f"Expected {expected_rows} submission rows; found {len(frame)}.")
    expected_ids = np.arange(1, expected_rows + 1, dtype="int64")
    if not is_integer_dtype(frame["ImageId"].dtype):
        raise ValueError("Submission ImageId values must be integers.")
    if not np.array_equal(frame["ImageId"].to_numpy(), expected_ids):
        raise ValueError("Submission ImageId values must be sequential from 1.")
    labels = frame["Label"]
    if labels.isna().any() or not is_integer_dtype(labels.dtype):
        raise ValueError("Submission labels must be non-null integers from 0 through 9.")
    if not labels.between(0, 9).all():
        raise ValueError("Submission labels must be in the range 0 through 9.")


def _validate_columns(frame: pd.DataFrame, expected: list[str], table_name: str) -> None:
    if frame.columns.duplicated().any():
        raise ValueError(f"{table_name.capitalize()} data must not contain duplicate columns.")
    if list(frame.columns) != expected:
        missing = sorted(set(expected) - set(frame.columns))
        extra = sorted(set(frame.columns) - set(expected))
        raise ValueError(
            f"{table_name.capitalize()} columns must match the expected schema and order. "
            f"Missing: {missing[:5]}; extra: {extra[:5]}."
        )


def _validate_nonempty(frame: pd.DataFrame, table_name: str) -> None:
    if frame.empty:
        raise ValueError(f"{table_name} must contain at least one row.")


def _validate_pixels(pixels: pd.DataFrame, table_name: str) -> None:
    if pixels.isna().any().any():
        raise ValueError(f"{table_name} cannot contain missing values.")
    if any(not is_numeric_dtype(dtype) or not is_integer_dtype(dtype) for dtype in pixels.dtypes):
        raise ValueError(f"{table_name} must contain integer pixel values.")
    values = pixels.to_numpy(copy=False)
    if np.any(values < 0) or np.any(values > 255):
        raise ValueError(f"{table_name} must be in the range 0 through 255.")
