"""Adaptive weighting controller for DAD training."""

from __future__ import annotations

from typing import Dict


class DivergenceWeightController:
    """Controls adaptive weighting of loss components during DAD training."""

    def __init__(
        self, alpha0: float = 1.0, beta0: float = 1.0, gamma0: float = 1.0
    ) -> None:
        self.alpha0 = alpha0
        self.beta0 = beta0
        self.gamma0 = gamma0
        self.alpha = alpha0
        self.beta = beta0
        self.gamma = gamma0

    def update_weights(
        self,
        teacher_divergences: Dict[int, float],
        student_divergences: Dict[int, float],
    ) -> None:
        """Update α, β, γ based on current divergence statistics."""
        eps = 1e-8
        mean_t = sum(teacher_divergences.values()) / max(len(teacher_divergences), 1)
        mean_s = sum(student_divergences.values()) / max(len(student_divergences), 1)

        self.alpha = self.alpha0 / (1 + mean_s)
        self.beta = self.beta0 * mean_t
        self.gamma = self.gamma0 * (mean_t / (mean_s + eps))

    def get_weights(self) -> Dict[str, float]:
        return {"alpha": self.alpha, "beta": self.beta, "gamma": self.gamma}

    def reset(self) -> None:
        self.alpha = self.alpha0
        self.beta = self.beta0
        self.gamma = self.gamma0
