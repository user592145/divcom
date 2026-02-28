"""Divergence-Aligned Distillation loss."""

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class DADLoss(nn.Module):
    """Combined loss for Divergence-Aligned Knowledge Distillation."""

    def __init__(
        self,
        tau: float = 4.0,
        alpha: float = 1.0,
        beta: float = 1.0,
        gamma: float = 1.0,
    ) -> None:
        """Args:
            tau: Temperature for logit softening in KD loss.
            alpha: Weight for task loss.
            beta: Weight for KD loss.
            gamma: Weight for DAD loss.
        """
        super().__init__()
        self.tau = tau
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.ce = nn.CrossEntropyLoss()

    def forward(
        self,
        student_logits: Tensor,
        teacher_logits: Tensor,
        targets: Tensor,
        student_divergences: Dict[int, float],
        teacher_divergences: Dict[int, float],
        alignment: Dict[int, int],
        alignment_weights: Dict[int, float],
    ) -> Dict[str, Tensor]:
        """Compute combined DAD loss.

        Args:
            student_logits: Student output logits, shape (B, C).
            teacher_logits: Teacher output logits, shape (B, C).
            targets: Ground truth labels, shape (B,).
            student_divergences: Student layer -> divergence.
            teacher_divergences: Teacher layer -> divergence.
            alignment: Student layer -> aligned teacher layer.
            alignment_weights: Teacher layer -> importance weight.

        Returns:
            Dict with 'total', 'task', 'kd', 'dad' loss tensors.
        """
        # Task loss
        loss_task = self.ce(student_logits, targets)

        # KD loss: KL divergence on softened logits
        student_soft = F.log_softmax(student_logits / self.tau, dim=1)
        teacher_soft = F.softmax(teacher_logits / self.tau, dim=1)
        loss_kd = (
            F.kl_div(student_soft, teacher_soft, reduction="batchmean")
            * self.tau ** 2
        )

        # DAD loss: symmetrized KL on divergence profiles
        loss_dad = self._compute_dad_loss(
            student_divergences, teacher_divergences,
            alignment, alignment_weights
        )

        total = self.alpha * loss_task + self.beta * loss_kd + self.gamma * loss_dad

        return {
            "total": total,
            "task": loss_task.detach(),
            "kd": loss_kd.detach(),
            "dad": loss_dad.detach() if isinstance(loss_dad, Tensor) else torch.tensor(loss_dad),
        }

    def _compute_dad_loss(
        self,
        student_div: Dict[int, float],
        teacher_div: Dict[int, float],
        alignment: Dict[int, int],
        weights: Dict[int, float],
    ) -> Tensor:
        """Compute L_DAD = sum_l w_{π(l)} * Ψ(D_{T,π(l)}, D_{S,l})."""
        loss = 0.0
        eps = 1e-8

        for s_layer, t_layer in alignment.items():
            if s_layer not in student_div or t_layer not in teacher_div:
                continue

            d_s = max(abs(student_div[s_layer]), eps)
            d_t = max(abs(teacher_div[t_layer]), eps)
            w = weights.get(t_layer, 1.0)

            # Symmetrized KL for scalar "distributions"
            sym_kl = 0.5 * (d_s * (torch.tensor(d_s / d_t).log())
                           + d_t * (torch.tensor(d_t / d_s).log()))

            loss += w * sym_kl

        return torch.tensor(loss, requires_grad=True)

    def update_weights(
        self, teacher_mean_div: float, student_mean_div: float
    ) -> None:
        """Adaptively rebalance α, β, γ based on divergence ratio."""
        eps = 1e-8
        ratio = teacher_mean_div / (student_mean_div + eps)

        self.alpha = self.alpha / (1 + student_mean_div)
        self.beta = self.beta * teacher_mean_div
        self.gamma = self.gamma * ratio
