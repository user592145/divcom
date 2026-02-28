"""Training loop with mixed precision and early stopping."""

from __future__ import annotations

import logging
from typing import Any, Callable, Optional

import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader

logger = logging.getLogger(__name__)


class Trainer:
    """Training loop for pretraining / fine-tuning.

    Supports mixed precision training via PyTorch's native AMP.
    """

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        criterion: nn.Module,
        scheduler: Optional[Any] = None,
        device: str = "cuda",
        mixed_precision: bool = True,
        gradient_clip: float = 1.0,
        early_stopping_patience: int = 10,
    ) -> None:
        self.model = model.to(device)
        self.optimizer = optimizer
        self.criterion = criterion
        self.scheduler = scheduler
        self.device = device
        self.use_amp = mixed_precision and device == "cuda"
        self.scaler = GradScaler(enabled=self.use_amp)
        self.gradient_clip = gradient_clip
        self.patience = early_stopping_patience

    def train(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        epochs: int,
        callback: Optional[Callable] = None,
    ) -> nn.Module:
        """Run training loop.

        Args:
            train_loader: Training data.
            val_loader: Validation data.
            epochs: Number of epochs.
            callback: Optional function called each epoch with (epoch, train_loss, val_acc).

        Returns:
            Model with best validation accuracy restored.
        """
        best_acc = 0.0
        best_state = None
        patience_counter = 0

        for epoch in range(epochs):
            # Train
            self.model.train()
            total_loss = 0.0
            for inputs, targets in train_loader:
                inputs, targets = inputs.to(self.device), targets.to(self.device)

                self.optimizer.zero_grad()

                with autocast(enabled=self.use_amp):
                    outputs = self.model(inputs)
                    loss = self.criterion(outputs, targets)

                self.scaler.scale(loss).backward()

                if self.gradient_clip > 0:
                    self.scaler.unscale_(self.optimizer)
                    nn.utils.clip_grad_norm_(self.model.parameters(), self.gradient_clip)

                self.scaler.step(self.optimizer)
                self.scaler.update()

                total_loss += loss.item()

            if self.scheduler is not None:
                self.scheduler.step()

            # Validate
            val_acc = self._validate(val_loader)
            avg_loss = total_loss / max(len(train_loader), 1)

            logger.info(
                f"Epoch {epoch+1}/{epochs}: loss={avg_loss:.4f}, val_acc={val_acc:.4f}"
            )

            if callback:
                callback(epoch, avg_loss, val_acc)

            # Early stopping
            if val_acc > best_acc:
                best_acc = val_acc
                best_state = {k: v.cpu().clone() for k, v in self.model.state_dict().items()}
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= self.patience:
                    logger.info(f"Early stopping at epoch {epoch+1}")
                    break

        if best_state is not None:
            self.model.load_state_dict(best_state)

        return self.model

    @torch.no_grad()
    def _validate(self, val_loader: DataLoader) -> float:
        self.model.eval()
        correct = total = 0
        for inputs, targets in val_loader:
            inputs, targets = inputs.to(self.device), targets.to(self.device)
            outputs = self.model(inputs)
            _, pred = outputs.max(1)
            correct += pred.eq(targets).sum().item()
            total += targets.size(0)
        return correct / max(total, 1)
