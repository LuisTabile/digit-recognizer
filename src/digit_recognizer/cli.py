"""Command-line workflow for evaluation, fitting, and Kaggle submission output."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import median

import pandas as pd

from digit_recognizer.evaluation import evaluate_candidates, fit_predict
from digit_recognizer.image_data import load_competition_data
from digit_recognizer.trainer import TrainingConfig
from digit_recognizer.validation import validate_submission


def run(
    train_path: Path,
    test_path: Path,
    sample_submission_path: Path,
    output_path: Path,
    report_path: Path,
    folds: int = 3,
    epochs: int = 3,
    patience: int = 3,
    batch_size: int = 128,
    random_state: int = 42,
    cpu_threads: int = 4,
) -> dict:
    """Run the complete competition workflow and return validation metadata."""
    data = load_competition_data(train_path, test_path, sample_submission_path)
    config = TrainingConfig(
        seed=random_state,
        batch_size=batch_size,
        max_epochs=epochs,
        patience=patience,
        cpu_threads=cpu_threads,
    )
    results, selected_model = evaluate_candidates(
        data.train_pixels,
        data.train_labels,
        folds=folds,
        random_state=random_state,
        training_config=config,
        progress=print,
    )
    final_epochs = None
    if selected_model == "cnn":
        selected_result = results[selected_model]
        final_epochs = max(1, int(median(selected_result.best_epochs)))
    predictions = fit_predict(
        data.train_pixels,
        data.train_labels,
        data.test_pixels,
        selected_model,
        training_config=config,
        final_epochs=final_epochs,
    )
    submission = pd.DataFrame({"ImageId": data.test_ids, "Label": predictions})
    validate_submission(submission, expected_rows=len(data.test_pixels))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(output_path, index=False)
    report = {
        "competition": "Kaggle Digit Recognizer",
        "metric": "accuracy",
        "training_rows": len(data.train_labels),
        "prediction_rows": len(data.test_pixels),
        "folds": folds,
        "random_state": random_state,
        "training_settings": {
            "cnn_max_epochs": epochs,
            "early_stopping_patience": patience,
            "batch_size": batch_size,
            "cpu_threads": cpu_threads,
        },
        "selected_model": selected_model,
        "final_cnn_epochs": final_epochs,
        "models": {
            name: {
                "fold_accuracy": list(result.fold_accuracies),
                "mean_accuracy": result.mean_accuracy,
                "std_accuracy": result.std_accuracy,
                "best_epochs": list(result.best_epochs),
            }
            for name, result in results.items()
        },
        "submission": str(output_path),
    }
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    """Parse command-line arguments and execute the training workflow."""
    parser = argparse.ArgumentParser(
        description="Train and validate a Kaggle Digit Recognizer submission."
    )
    parser.add_argument("--train", type=Path, default=Path("data/train.csv"))
    parser.add_argument("--test", type=Path, default=Path("data/test.csv"))
    parser.add_argument(
        "--sample-submission", type=Path, default=Path("data/sample_submission.csv")
    )
    parser.add_argument("--output", type=Path, default=Path("output/submission.csv"))
    parser.add_argument("--report", type=Path, default=Path("reports/validation.json"))
    parser.add_argument("--folds", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--cpu-threads", type=int, default=4)
    args = parser.parse_args(argv)
    if args.epochs < 1 or args.patience < 1 or args.batch_size < 1:
        parser.error("epochs, patience, and batch-size must be positive.")
    if args.cpu_threads < 1:
        parser.error("cpu-threads must be positive.")

    report = run(
        args.train,
        args.test,
        args.sample_submission,
        args.output,
        args.report,
        folds=args.folds,
        epochs=args.epochs,
        patience=args.patience,
        batch_size=args.batch_size,
        random_state=args.random_state,
        cpu_threads=args.cpu_threads,
    )
    for name, metrics in report["models"].items():
        print(
            f"{name}: {metrics['mean_accuracy']:.4f} "
            f"+/- {metrics['std_accuracy']:.4f}"
        )
    print(
        f"Selected: {report['selected_model']}; wrote {report['prediction_rows']} "
        f"predictions to {report['submission']}"
    )
    return 0
