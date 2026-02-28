"""Iterative Divergence-Aware Pruning (IDAP) engine."""

from __future__ import annotations

import copy
import logging
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from divcom.pruning.scorer import DivergenceImportanceScorer
from divcom.pruning.scheduler import AdaptivePruningSchedule

logger = logging.getLogger(__name__)


class IDAPPruner:
    """Full IDAP pruning engine with rollback and fine-tuning."""

    def __init__(
        self,
        scorer: DivergenceImportanceScorer | None = None,
        device: str = "cuda",
    ) -> None:
        self.scorer = scorer or DivergenceImportanceScorer(device=device)
        self.device = device

    def prune(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        config: Any,
    ) -> nn.Module:
        """Execute IDAP pruning procedure.

        Args:
            model: Model to prune.
            train_loader: Training data.
            val_loader: Validation data.
            config: Must have attributes: p0, T, alpha, max_accuracy_drop,
                    finetune_epochs, finetune_lr.

        Returns:
            Pruned and fine-tuned model.
        """
        model = model.to(self.device)
        schedule = AdaptivePruningSchedule(
            p0=config.p0, T=config.T, alpha=config.alpha
        )

        # Initial validation
        p0_acc = self._validate(model, val_loader)
        logger.info(f"IDAP: Initial accuracy = {p0_acc:.4f}")

        # Score all weights
        logger.info("IDAP: Computing divergence-based importance scores...")
        scores = self.scorer.score(model, train_loader)

        # Flatten and sort all scores globally
        all_scores, all_names, all_indices = self._flatten_scores(scores, model)
        sorted_order = all_scores.argsort()

        # Iterative pruning
        masks: Dict[str, torch.Tensor] = {}
        for name, param in model.named_parameters():
            masks[name] = torch.ones_like(param.data, dtype=torch.bool)

        history: List[Tuple[float, float]] = []
        best_model_state = copy.deepcopy(model.state_dict())
        best_masks = copy.deepcopy(masks)

        for t in range(1, config.T + 1):
            p_t = schedule.rate(t)
            cutoff = int(p_t * len(all_scores))
            cutoff = min(cutoff, len(all_scores) - 1)

            # Create pruning mask: zero out bottom-p_t fraction
            pruned_indices = sorted_order[:cutoff]

            # Build masks from flat indices
            temp_masks = self._build_masks(
                pruned_indices, all_names, all_indices, model
            )

            # Apply masks
            temp_state = copy.deepcopy(model.state_dict())
            self._apply_masks(model, temp_masks)

            # Validate
            acc_t = self._validate(model, val_loader)
            drop = p0_acc - acc_t

            logger.info(
                f"IDAP iter {t}/{config.T}: prune_rate={p_t:.4f}, "
                f"acc={acc_t:.4f}, drop={drop:.4f}"
            )

            if drop <= config.max_accuracy_drop:
                history.append((p_t, acc_t))
                best_model_state = copy.deepcopy(model.state_dict())
                best_masks = copy.deepcopy(temp_masks)
            else:
                logger.info(f"IDAP: Accuracy drop {drop:.4f} exceeds threshold. Rolling back.")
                model.load_state_dict(temp_state)
                break

        # Restore best valid state
        model.load_state_dict(best_model_state)
        self._apply_masks(model, best_masks)

        if history:
            best_rate, best_acc = max(history, key=lambda x: x[0])
            sparsity = self._compute_sparsity(model)
            logger.info(
                f"IDAP: Best prune rate = {best_rate:.4f}, "
                f"acc = {best_acc:.4f}, sparsity = {sparsity:.2%}"
            )

        # Fine-tune to recover accuracy
        logger.info("IDAP: Fine-tuning pruned model...")
        model = self._finetune(
            model, train_loader, val_loader, best_masks,
            epochs=config.finetune_epochs, lr=config.finetune_lr
        )

        final_acc = self._validate(model, val_loader)
        logger.info(f"IDAP: Final accuracy after fine-tuning = {final_acc:.4f}")

        return model

    def _flatten_scores(
        self, scores: Dict[str, torch.Tensor], model: nn.Module
    ) -> Tuple[torch.Tensor, List[str], List[torch.Tensor]]:
        """Flatten per-parameter score tensors into a single sorted array."""
        flat_scores = []
        names = []
        indices = []

        for name, param in model.named_parameters():
            if name in scores:
                s = scores[name].flatten()
                flat_scores.append(s)
                names.extend([name] * len(s))
                indices.append(torch.arange(len(s)))

        return torch.cat(flat_scores), names, torch.cat(indices)

    def _build_masks(
        self,
        pruned_flat_indices: torch.Tensor,
        all_names: List[str],
        all_indices: torch.Tensor,
        model: nn.Module,
    ) -> Dict[str, torch.Tensor]:
        """Convert flat pruned indices back to per-parameter masks."""
        masks: Dict[str, torch.Tensor] = {}
        for name, param in model.named_parameters():
            masks[name] = torch.ones_like(param.data, dtype=torch.bool)

        for flat_idx in pruned_flat_indices:
            idx = flat_idx.item()
            name = all_names[idx]
            local_idx = all_indices[idx].item()
            masks[name].flatten()[local_idx] = False

        return masks

    def _apply_masks(self, model: nn.Module, masks: Dict[str, torch.Tensor]) -> None:
        """Zero out pruned weights."""
        with torch.no_grad():
            for name, param in model.named_parameters():
                if name in masks:
                    param.data.mul_(masks[name].to(param.device).float())

    @torch.no_grad()
    def _validate(self, model: nn.Module, val_loader: DataLoader) -> float:
        """Compute validation accuracy."""
        model.eval()
        correct = 0
        total = 0
        for inputs, targets in val_loader:
            inputs, targets = inputs.to(self.device), targets.to(self.device)
            outputs = model(inputs)
            _, predicted = outputs.max(1)
            correct += predicted.eq(targets).sum().item()
            total += targets.size(0)
        model.train()
        return correct / max(total, 1)

    def _finetune(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        masks: Dict[str, torch.Tensor],
        epochs: int = 5,
        lr: float = 1e-4,
    ) -> nn.Module:
        """Fine-tune the pruned model while maintaining the sparsity pattern."""
        model.train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
        criterion = nn.CrossEntropyLoss()

        for epoch in range(epochs):
            total_loss = 0.0
            for inputs, targets in train_loader:
                inputs, targets = inputs.to(self.device), targets.to(self.device)
                optimizer.zero_grad()
                outputs = model(inputs)
                loss = criterion(outputs, targets)
                loss.backward()
                optimizer.step()

                # Re-apply masks to maintain sparsity
                self._apply_masks(model, masks)
                total_loss += loss.item()

            val_acc = self._validate(model, val_loader)
            logger.info(
                f"  Finetune epoch {epoch+1}/{epochs}: "
                f"loss={total_loss/len(train_loader):.4f}, val_acc={val_acc:.4f}"
            )

        return model

    @staticmethod
    def _compute_sparsity(model: nn.Module) -> float:
        """Compute fraction of zero weights."""
        total = 0
        zeros = 0
        for param in model.parameters():
            total += param.numel()
            zeros += (param.data == 0).sum().item()
        return zeros / max(total, 1)
