"""End-to-end tests for the command-line training workflow."""

import json

import pandas as pd

from digit_recognizer.cli import run
from digit_recognizer.validation import PIXEL_COLUMNS, validate_submission


def test_cli_writes_valid_submission_and_metrics_report(tmp_path, synthetic_frames):
    train, test, sample = synthetic_frames
    train_path = tmp_path / "train.csv"
    test_path = tmp_path / "test.csv"
    sample_path = tmp_path / "sample_submission.csv"
    output_path = tmp_path / "output" / "submission.csv"
    report_path = tmp_path / "reports" / "validation.json"
    train.to_csv(train_path, index=False)
    test.to_csv(test_path, index=False)
    sample.to_csv(sample_path, index=False)

    report = run(
        train_path,
        test_path,
        sample_path,
        output_path,
        report_path,
        folds=2,
        epochs=1,
        patience=1,
        batch_size=64,
        cpu_threads=2,
    )

    submission = pd.read_csv(output_path)
    validate_submission(submission, expected_rows=len(test))
    saved_report = json.loads(report_path.read_text(encoding="utf-8"))
    assert list(submission.columns) == ["ImageId", "Label"]
    assert submission["ImageId"].tolist() == sample["ImageId"].tolist()
    assert report["prediction_rows"] == len(test)
    assert saved_report["training_settings"]["cnn_max_epochs"] == 1
    assert saved_report["selected_model"] in {"cnn", "logistic_regression"}
    assert set(saved_report["models"]) == {"cnn", "logistic_regression"}


def test_test_fixture_has_expected_pixel_schema(synthetic_frames):
    _, test, _ = synthetic_frames
    assert test.columns.tolist() == PIXEL_COLUMNS
