"""Tests for the model output contract."""

import torch

from digit_recognizer.models import DigitCNN, build_logistic_regression


def test_cnn_returns_ten_class_logits_per_image():
    model = DigitCNN()
    logits = model(torch.zeros((4, 1, 28, 28)))
    assert logits.shape == (4, 10)


def test_logistic_baseline_is_multiclass_classifier():
    model = build_logistic_regression(max_iter=25)
    assert model.loss == "log_loss"
    assert model.max_iter == 25
