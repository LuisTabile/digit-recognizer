"""Image-classification model definitions and baseline estimator factory."""

from __future__ import annotations

from sklearn.linear_model import SGDClassifier
from torch import nn


class DigitCNN(nn.Module):
    """Compact convolutional classifier for single-channel 28 by 28 digits."""

    def __init__(self, dropout: float = 0.25) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
            nn.Dropout2d(dropout),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
            nn.Dropout2d(dropout),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 7 * 7, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, 10),
        )

    def forward(self, images):
        """Return one unnormalized class score for each digit class."""
        return self.classifier(self.features(images))


def build_logistic_regression(max_iter: int = 100) -> SGDClassifier:
    """Create an efficient logistic-loss linear baseline trained by SGD."""
    return SGDClassifier(
        loss="log_loss",
        alpha=1e-4,
        max_iter=max_iter,
        tol=1e-3,
        random_state=42,
        n_jobs=1,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=5,
    )
