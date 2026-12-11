"""Tests for CNN training, checkpoint restoration, and inference."""

import numpy as np

from digit_recognizer.trainer import CNNTrainer, TrainingConfig


def test_trainer_fits_one_epoch_and_predicts_valid_digit_labels():
    generator = np.random.default_rng(4)
    train_pixels = generator.integers(0, 256, size=(40, 784), dtype=np.uint8)
    train_labels = np.tile(np.arange(10, dtype=np.int64), 4)
    validation_pixels = generator.integers(0, 256, size=(20, 784), dtype=np.uint8)
    validation_labels = np.tile(np.arange(10, dtype=np.int64), 2)
    trainer = CNNTrainer(
        TrainingConfig(batch_size=10, max_epochs=1, patience=1, cpu_threads=2),
        device="cpu",
    )

    summary = trainer.fit_with_early_stopping(
        train_pixels,
        train_labels,
        validation_pixels,
        validation_labels,
    )
    predictions = trainer.predict(validation_pixels)

    assert summary.best_epoch == 1
    assert 0.0 <= summary.best_validation_accuracy <= 1.0
    assert predictions.shape == (20,)
    assert set(predictions) <= set(range(10))


def test_prediction_requires_a_fitted_model():
    trainer = CNNTrainer(TrainingConfig(max_epochs=1), device="cpu")
    pixels = np.zeros((1, 784), dtype=np.uint8)
    try:
        trainer.predict(pixels)
    except RuntimeError as error:
        assert "must be fitted" in str(error)
    else:
        raise AssertionError("An unfitted CNN must not produce predictions.")
