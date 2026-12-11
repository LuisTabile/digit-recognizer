"""Reproducible CNN training, early stopping, and inference helpers."""

from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from digit_recognizer.image_data import DigitImageDataset
from digit_recognizer.models import DigitCNN


@dataclass(frozen=True)
class TrainingConfig:
    """Hyperparameters shared by fold evaluation and final model fitting."""

    seed: int = 42
    batch_size: int = 128
    max_epochs: int = 12
    patience: int = 3
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    validation_fraction: float = 0.1
    cpu_threads: int = 4
    num_workers: int = 0


@dataclass(frozen=True)
class TrainingSummary:
    """Early-stopping outcome for one CNN fit."""

    best_epoch: int
    best_validation_accuracy: float
    best_validation_loss: float


class CNNTrainer:
    """Train a fresh CNN reproducibly on CPU or CUDA and predict digit labels."""

    def __init__(
        self,
        config: TrainingConfig | None = None,
        device: str | torch.device | None = None,
    ) -> None:
        self.config = config or TrainingConfig()
        selected_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.device = torch.device(selected_device)
        if self.device.type == "cpu":
            torch.set_num_threads(max(1, self.config.cpu_threads))
        self.model_: DigitCNN | None = None
        self.summary_: TrainingSummary | None = None

    def fit_with_early_stopping(
        self,
        train_pixels: np.ndarray,
        train_labels: np.ndarray,
        validation_pixels: np.ndarray,
        validation_labels: np.ndarray,
    ) -> TrainingSummary:
        """Fit on a training partition and restore the best validation-loss weights."""
        train_dataset = DigitImageDataset(train_pixels, train_labels)
        validation_dataset = DigitImageDataset(validation_pixels, validation_labels)
        if not len(train_dataset) or not len(validation_dataset):
            raise ValueError("Training and validation partitions must both be non-empty.")
        self._seed_everything()
        train_loader = self._make_loader(train_dataset, shuffle=True)
        validation_loader = self._make_loader(validation_dataset, shuffle=False)
        model = DigitCNN().to(self.device)
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
        )
        loss_function = nn.CrossEntropyLoss()
        best_loss = float("inf")
        best_accuracy = 0.0
        best_epoch = 0
        best_state = None
        epochs_without_improvement = 0

        for epoch in range(1, self.config.max_epochs + 1):
            self._train_epoch(model, train_loader, optimizer, loss_function)
            validation_loss, validation_accuracy = self._evaluate(
                model, validation_loader, loss_function
            )
            if validation_loss < best_loss - 1e-4:
                best_loss = validation_loss
                best_accuracy = validation_accuracy
                best_epoch = epoch
                best_state = {
                    name: value.detach().cpu().clone()
                    for name, value in model.state_dict().items()
                }
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
                if epochs_without_improvement >= self.config.patience:
                    break

        if best_state is None:
            raise RuntimeError("CNN training did not produce a valid checkpoint.")
        model.load_state_dict(best_state)
        self.model_ = model
        self.summary_ = TrainingSummary(best_epoch, best_accuracy, best_loss)
        return self.summary_

    def fit_fixed_epochs(
        self, pixels: np.ndarray, labels: np.ndarray, epochs: int
    ) -> CNNTrainer:
        """Fit a fresh model on all supplied rows for a fixed number of epochs."""
        if epochs < 1:
            raise ValueError("The final CNN fit requires at least one epoch.")
        dataset = DigitImageDataset(pixels, labels)
        if not len(dataset):
            raise ValueError("Training data must contain at least one image.")
        self._seed_everything()
        loader = self._make_loader(dataset, shuffle=True)
        model = DigitCNN().to(self.device)
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
        )
        loss_function = nn.CrossEntropyLoss()
        for _ in range(epochs):
            self._train_epoch(model, loader, optimizer, loss_function)
        self.model_ = model
        self.summary_ = None
        return self

    def predict(self, pixels: np.ndarray) -> np.ndarray:
        """Predict one integer digit label for each flattened pixel row."""
        if self.model_ is None:
            raise RuntimeError("The CNN must be fitted before prediction.")
        dataset = DigitImageDataset(pixels)
        loader = self._make_loader(dataset, shuffle=False)
        self.model_.eval()
        predictions = []
        with torch.inference_mode():
            for images in loader:
                logits = self.model_(images.to(self.device))
                predictions.append(logits.argmax(dim=1).cpu().numpy())
        if not predictions:
            return np.empty(0, dtype=np.int64)
        return np.concatenate(predictions).astype(np.int64, copy=False)

    def _make_loader(self, dataset: DigitImageDataset, shuffle: bool) -> DataLoader:
        generator = torch.Generator()
        generator.manual_seed(self.config.seed)
        return DataLoader(
            dataset,
            batch_size=self.config.batch_size,
            shuffle=shuffle,
            num_workers=self.config.num_workers,
            pin_memory=self.device.type == "cuda",
            generator=generator if shuffle else None,
        )

    def _train_epoch(
        self,
        model: DigitCNN,
        loader: DataLoader,
        optimizer: torch.optim.Optimizer,
        loss_function: nn.Module,
    ) -> None:
        model.train()
        for images, labels in loader:
            images = images.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_function(model(images), labels)
            loss.backward()
            optimizer.step()

    def _evaluate(
        self,
        model: DigitCNN,
        loader: DataLoader,
        loss_function: nn.Module,
    ) -> tuple[float, float]:
        model.eval()
        total_loss = 0.0
        correct = 0
        count = 0
        with torch.inference_mode():
            for images, labels in loader:
                images = images.to(self.device, non_blocking=True)
                labels = labels.to(self.device, non_blocking=True)
                logits = model(images)
                total_loss += float(loss_function(logits, labels)) * len(labels)
                correct += int((logits.argmax(dim=1) == labels).sum())
                count += len(labels)
        if not count:
            raise ValueError("Validation data must contain at least one image.")
        return total_loss / count, correct / count

    def _seed_everything(self) -> None:
        random.seed(self.config.seed)
        np.random.seed(self.config.seed)
        torch.manual_seed(self.config.seed)
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(self.config.seed)
