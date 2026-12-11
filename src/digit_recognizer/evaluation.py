"""Stratified candidate evaluation and full-data prediction helpers."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold, train_test_split

from digit_recognizer.image_data import normalize_pixel_matrix
from digit_recognizer.models import build_logistic_regression
from digit_recognizer.trainer import CNNTrainer, TrainingConfig


@dataclass(frozen=True)
class CandidateResult:
    """Fold-level accuracy and best CNN epochs for a candidate model."""

    name: str
    fold_accuracies: tuple[float, ...]
    best_epochs: tuple[int, ...] = ()

    @property
    def mean_accuracy(self) -> float:
        """Return mean accuracy across the evaluation folds."""
        return float(np.mean(self.fold_accuracies))

    @property
    def std_accuracy(self) -> float:
        """Return population standard deviation across evaluation folds."""
        return float(np.std(self.fold_accuracies))


def evaluate_candidates(
    pixels: np.ndarray,
    labels: np.ndarray,
    folds: int = 3,
    random_state: int = 42,
    training_config: TrainingConfig | None = None,
    progress: Callable[[str], None] | None = None,
) -> tuple[dict[str, CandidateResult], str]:
    """Compare logistic regression and CNN using shared stratified folds."""
    if folds < 2:
        raise ValueError("Cross-validation requires at least two folds.")
    class_counts = np.bincount(np.asarray(labels, dtype=np.int64), minlength=10)
    if class_counts.min() < folds:
        raise ValueError("Each digit class must have at least as many rows as CV folds.")
    X = normalize_pixel_matrix(pixels)
    y = np.asarray(labels, dtype=np.int64)
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=random_state)
    logistic_scores: list[float] = []
    cnn_scores: list[float] = []
    best_epochs: list[int] = []
    base_config = training_config or TrainingConfig(seed=random_state)

    for fold_index, (train_indices, validation_indices) in enumerate(splitter.split(X, y)):
        if progress:
            progress(f"Logistic regression: fold {fold_index + 1}/{folds}")
        logistic = build_logistic_regression()
        logistic.fit(X[train_indices], y[train_indices])
        logistic_scores.append(
            float(accuracy_score(y[validation_indices], logistic.predict(X[validation_indices])))
        )

        fold_X = pixels[train_indices]
        fold_y = y[train_indices]
        inner_train_indices, early_stop_indices = train_test_split(
            np.arange(len(fold_y)),
            test_size=base_config.validation_fraction,
            random_state=random_state + fold_index,
            stratify=fold_y,
        )
        fold_config = replace(base_config, seed=random_state + fold_index)
        if progress:
            progress(f"CNN: fold {fold_index + 1}/{folds}")
        trainer = CNNTrainer(fold_config)
        trainer.fit_with_early_stopping(
            fold_X[inner_train_indices],
            fold_y[inner_train_indices],
            fold_X[early_stop_indices],
            fold_y[early_stop_indices],
        )
        cnn_predictions = trainer.predict(pixels[validation_indices])
        cnn_scores.append(float(accuracy_score(y[validation_indices], cnn_predictions)))
        if trainer.summary_ is None:
            raise RuntimeError("CNN early stopping did not return an epoch summary.")
        best_epochs.append(trainer.summary_.best_epoch)

    results = {
        "logistic_regression": CandidateResult("logistic_regression", tuple(logistic_scores)),
        "cnn": CandidateResult("cnn", tuple(cnn_scores), tuple(best_epochs)),
    }
    winner = max(
        results,
        key=lambda name: (results[name].mean_accuracy, -results[name].std_accuracy),
    )
    return results, winner


def fit_predict(
    train_pixels: np.ndarray,
    train_labels: np.ndarray,
    test_pixels: np.ndarray,
    model_name: str,
    training_config: TrainingConfig | None = None,
    final_epochs: int | None = None,
) -> np.ndarray:
    """Fit the selected candidate on all labeled rows and predict test digits."""
    if model_name == "logistic_regression":
        model = build_logistic_regression()
        model.fit(normalize_pixel_matrix(train_pixels), train_labels)
        return model.predict(normalize_pixel_matrix(test_pixels)).astype(np.int64)
    if model_name == "cnn":
        if final_epochs is None or final_epochs < 1:
            raise ValueError("A positive final_epochs value is required to fit the CNN.")
        trainer = CNNTrainer(training_config)
        trainer.fit_fixed_epochs(train_pixels, train_labels, epochs=final_epochs)
        return trainer.predict(test_pixels)
    raise ValueError("Unknown model. Choose from 'logistic_regression' or 'cnn'.")
