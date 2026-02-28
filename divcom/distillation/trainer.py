"""DAD training loop."""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from divcom.divergence.flow import FlowDivergence
from divcom.divergence.alignment import DivergenceAligner
from divcom.distillation.loss import DADLoss
from divcom.distillation.weighting import DivergenceWeightController

logger = logging.getLogger(__name__)


class DADTrainer:
    """Divergence-Aligned Knowledge Distillation trainer."""

    def __init__(
        self,
        flow_divergence: FlowDivergence | None = None,
        device: str = "cuda",
    ) -> None:
        self.flow_div = flow_divergence or FlowDivergence()
        self.aligner = DivergenceAligner(self.flow_div)
        self.device = device

    def train(
        self,
        teacher: nn.Module,
        student: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        config: Any,
    ) -> nn.Module:
        """Execute DAD training.

        Args:
            teacher: Pretrained teacher model (frozen).
            student: Student model to train.
            train_loader: Training data.
            val_loader: Validation data.
            config: Must have: tau, alpha0, beta0, gamma0, epochs, lr,
                    weight_decay, lambda_transition.

        Returns:
            Trained student model.
        """
        teacher = teacher.to(self.device).eval()
        student = student.to(self.device).train()

        # Phase 1: Precompute teacher divergence profile
        logger.info("DAD: Precomputing teacher divergence profile...")
        teacher_divs = self._compute_divergence_profile(teacher, val_loader)
        teacher_cum_profile = self.flow_div.cumulative_profile(teacher_divs)
        alignment_weights = self.aligner.compute_alignment_weights(
            teacher_divs, lambda_transition=config.get("lambda_transition", 0.1)
        )
        logger.info(f"DAD: Teacher has {len(teacher_divs)} divergence-measured layers")

        # Setup
        loss_fn = DADLoss(
            tau=config.tau,
            alpha=config.alpha0,
            beta=config.beta0,
            gamma=config.gamma0,
        )
        weight_ctrl = DivergenceWeightController(
            alpha0=config.alpha0, beta0=config.beta0, gamma0=config.gamma0
        )
        optimizer = torch.optim.AdamW(
            student.parameters(),
            lr=config.lr,
            weight_decay=config.get("weight_decay", 1e-4),
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=config.epochs
        )

        best_acc = 0.0
        best_state = None

        for epoch in range(config.epochs):
            student.train()
            epoch_losses = {"total": 0, "task": 0, "kd": 0, "dad": 0}
            num_batches = 0

            for inputs, targets in train_loader:
                inputs = inputs.to(self.device)
                targets = targets.to(self.device)

                # Teacher forward (no grad)
                with torch.no_grad():
                    if hasattr(teacher, "forward_with_activations"):
                        teacher_logits, teacher_acts = teacher.forward_with_activations(inputs)
                    else:
                        teacher_logits = teacher(inputs)
                        teacher_acts = None

                # Student forward
                if hasattr(student, "forward_with_activations"):
                    student_logits, student_acts = student.forward_with_activations(inputs)
                else:
                    student_logits = student(inputs)
                    student_acts = None

                # Compute divergences if activations available
                if teacher_acts and student_acts and len(teacher_acts) >= 3 and len(student_acts) >= 3:
                    with torch.no_grad():
                        t_divs = self.flow_div.compute_layer_divergence(teacher_acts)
                    s_divs = self.flow_div.compute_layer_divergence(student_acts)

                    s_cum = self.flow_div.cumulative_profile(s_divs)
                    alignment = self.aligner.compute_alignment(
                        teacher_cum_profile, s_cum
                    )

                    # Adaptive weight update
                    weight_ctrl.update_weights(t_divs, s_divs)
                    w = weight_ctrl.get_weights()
                    loss_fn.alpha = w["alpha"]
                    loss_fn.beta = w["beta"]
                    loss_fn.gamma = w["gamma"]
                else:
                    t_divs = teacher_divs
                    s_divs = {k: 0.0 for k in teacher_divs}
                    alignment = {i: i for i in teacher_divs}

                losses = loss_fn(
                    student_logits, teacher_logits, targets,
                    s_divs, t_divs, alignment, alignment_weights
                )

                optimizer.zero_grad()
                losses["total"].backward()
                torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
                optimizer.step()

                for k in epoch_losses:
                    epoch_losses[k] += losses[k].item() if isinstance(losses[k], torch.Tensor) else losses[k]
                num_batches += 1

            scheduler.step()

            # Validation
            val_acc = self._validate(student, val_loader)
            avg_losses = {k: v / max(num_batches, 1) for k, v in epoch_losses.items()}
            logger.info(
                f"DAD epoch {epoch+1}/{config.epochs}: "
                f"loss={avg_losses['total']:.4f} "
                f"(task={avg_losses['task']:.4f}, kd={avg_losses['kd']:.4f}, "
                f"dad={avg_losses['dad']:.4f}), val_acc={val_acc:.4f}"
            )

            if val_acc > best_acc:
                best_acc = val_acc
                best_state = {k: v.cpu().clone() for k, v in student.state_dict().items()}

        if best_state is not None:
            student.load_state_dict(best_state)
            logger.info(f"DAD: Restored best model with val_acc={best_acc:.4f}")

        return student

    @torch.no_grad()
    def _compute_divergence_profile(
        self, model: nn.Module, dataloader: DataLoader, max_batches: int = 10
    ) -> Dict[int, float]:
        """Compute average divergence profile over a dataset."""
        model.eval()
        accumulated: Dict[int, float] = {}
        count = 0

        for batch_idx, (inputs, _) in enumerate(dataloader):
            if batch_idx >= max_batches:
                break
            inputs = inputs.to(self.device)

            if hasattr(model, "forward_with_activations"):
                _, activations = model.forward_with_activations(inputs)
            else:
                continue

            if len(activations) < 3:
                continue

            divs = self.flow_div.compute_layer_divergence(activations)
            for k, v in divs.items():
                accumulated[k] = accumulated.get(k, 0.0) + v
            count += 1

        for k in accumulated:
            accumulated[k] /= max(count, 1)

        return accumulated

    @torch.no_grad()
    def _validate(self, model: nn.Module, val_loader: DataLoader) -> float:
        model.eval()
        correct = total = 0
        for inputs, targets in val_loader:
            inputs, targets = inputs.to(self.device), targets.to(self.device)
            outputs = model(inputs)
            _, pred = outputs.max(1)
            correct += pred.eq(targets).sum().item()
            total += targets.size(0)
        return correct / max(total, 1)
