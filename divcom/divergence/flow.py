"""Flow divergence computation."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from torch import Tensor


class FlowDivergence:
    """Computes layer-wise and weight-level flow divergence."""

    def __init__(self, epsilon: float = 1e-8, aggregation: str = "mean") -> None:
        """Args:
            epsilon: Numerical stability constant.
            aggregation: How to aggregate across batch dimension. 'mean' | 'max' | 'per_sample'.
        """
        self.epsilon = epsilon
        self.aggregation = aggregation

    def compute_layer_divergence(
        self, activations: List[Tensor]
    ) -> Dict[int, float]:
        """Compute flow divergence for each interior layer.

        Args:
            activations: List of activation tensors [h_0, h_1, ..., h_L],
                each of shape (batch, *feature_dims). Must have len >= 3.

        Returns:
            Dict mapping layer index l -> divergence D_l, for l in [1, L-1].
        """
        assert len(activations) >= 3, "Need at least 3 activation snapshots for finite differences."

        divergences: Dict[int, float] = {}
        for l in range(1, len(activations) - 1):
            h_prev = activations[l - 1].flatten(1).float()  # (B, D)
            h_curr = activations[l].flatten(1).float()
            h_next = activations[l + 1].flatten(1).float()

            divergences[l] = self._compute_single(h_prev, h_curr, h_next)

        return divergences

    def _compute_single(
        self, h_prev: Tensor, h_curr: Tensor, h_next: Tensor
    ) -> float:
        """Compute D_l for a single layer triplet."""
        velocity = h_curr - h_prev  # (B, D)
        acceleration = h_next - 2 * h_curr + h_prev  # (B, D)

        h_norm = h_curr.norm(dim=1, keepdim=True) + self.epsilon  # (B, 1)
        vel_norm = velocity.norm(dim=1, keepdim=True) + self.epsilon
        acc_norm = acceleration.norm(dim=1, keepdim=True) + self.epsilon

        # Normalized magnitudes
        rel_acc = (acc_norm / h_norm).squeeze(1)  # (B,)
        rel_vel = (vel_norm / h_norm).squeeze(1)

        # Cosine similarity (directional alignment)
        cos_sim = (acceleration * velocity).sum(dim=1) / (
            acc_norm.squeeze(1) * vel_norm.squeeze(1) + self.epsilon
        )  # (B,)

        # Per-sample divergence
        div_per_sample = rel_acc * rel_vel * cos_sim  # (B,)

        if self.aggregation == "mean":
            return div_per_sample.mean().item()
        elif self.aggregation == "max":
            return div_per_sample.max().item()
        else:
            return div_per_sample.mean().item()

    def compute_weight_divergence(
        self,
        model: nn.Module,
        activations: List[Tensor],
        layer_modules: Optional[List[nn.Module]] = None,
    ) -> Dict[str, Tensor]:
        """Compute per-weight divergence gradient: |dD_l/dw_i| * |w_i|.

        Args:
            model: The neural network.
            activations: Activation tensors (must have grad enabled).
            layer_modules: Optional list of modules corresponding to layers.

        Returns:
            Dict mapping parameter name -> importance tensor (same shape as param).
        """
        # Compute total divergence as a differentiable scalar
        total_div = torch.tensor(0.0, device=activations[0].device, requires_grad=True)
        divs = []

        for l in range(1, len(activations) - 1):
            h_prev = activations[l - 1].flatten(1)
            h_curr = activations[l].flatten(1)
            h_next = activations[l + 1].flatten(1)

            velocity = h_curr - h_prev
            acceleration = h_next - 2 * h_curr + h_prev

            h_norm = h_curr.norm(dim=1, keepdim=True) + self.epsilon
            vel_norm = velocity.norm(dim=1, keepdim=True) + self.epsilon
            acc_norm = acceleration.norm(dim=1, keepdim=True) + self.epsilon

            rel_acc = acc_norm / h_norm
            rel_vel = vel_norm / h_norm
            cos_sim = (acceleration * velocity).sum(dim=1, keepdim=True) / (
                acc_norm * vel_norm + self.epsilon
            )

            div_l = (rel_acc * rel_vel * cos_sim).mean()
            divs.append(div_l)

        total_div = sum(divs)
        total_div.backward(retain_graph=True)

        importance: Dict[str, Tensor] = {}
        for name, param in model.named_parameters():
            if param.grad is not None:
                importance[name] = (param.grad.abs() * param.data.abs()).detach()
            else:
                importance[name] = torch.zeros_like(param.data)

        return importance

    def cumulative_profile(self, divergences: Dict[int, float]) -> Tensor:
        """Compute normalized cumulative divergence profile.
        
        Args:
            divergences: Layer index -> divergence value.

        Returns:
            Tensor of shape (L,) with values in [0, 1].
        """
        if not divergences:
            return torch.tensor([])

        sorted_keys = sorted(divergences.keys())
        values = torch.tensor([divergences[k] for k in sorted_keys])
        cumsum = values.cumsum(0)
        total = cumsum[-1] + self.epsilon
        return cumsum / total
