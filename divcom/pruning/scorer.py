"""Divergence-based weight importance scoring."""

from __future__ import annotations

from typing import Dict, List, Optional

import torch
import torch.nn as nn
from torch import Tensor
from torch.utils.data import DataLoader
from tqdm import tqdm

from divcom.divergence.flow import FlowDivergence


class DivergenceImportanceScorer:
    """Scores each weight by its influence on flow divergence."""
    def __init__(
        self,
        flow_divergence: FlowDivergence | None = None,
        num_batches: int = 10,
        device: str = "cuda",
    ) -> None:
        self.flow_div = flow_divergence or FlowDivergence()
        self.num_batches = num_batches
        self.device = device

    @torch.enable_grad()
    def score(
        self,
        model: nn.Module,
        dataloader: DataLoader,
        activation_extractor: Optional[callable] = None,
    ) -> Dict[str, Tensor]:
        """Compute divergence-based importance scores for all parameters.

        Args:
            model: The network to score.
            dataloader: Data for computing activations.
            activation_extractor: Callable that takes (model, batch) and returns
                list of activation tensors. If None, uses model.forward_with_activations.

        Returns:
            Dict mapping parameter name -> importance score tensor.
        """
        model = model.to(self.device)
        model.train()

        # Accumulate importance across batches
        accumulated: Dict[str, Tensor] = {}
        for name, param in model.named_parameters():
            accumulated[name] = torch.zeros_like(param.data)

        count = 0
        for batch_idx, (inputs, _) in enumerate(dataloader):
            if batch_idx >= self.num_batches:
                break

            inputs = inputs.to(self.device)
            model.zero_grad()

            # Get activations with gradient tracking
            if activation_extractor is not None:
                activations = activation_extractor(model, inputs)
            elif hasattr(model, "forward_with_activations"):
                _, activations = model.forward_with_activations(inputs)
            else:
                raise ValueError(
                    "Model must have forward_with_activations() or provide activation_extractor"
                )

            # Compute total divergence as differentiable scalar
            total_div = self._differentiable_divergence(activations)
            total_div.backward()

            # Accumulate |grad| * |weight|
            for name, param in model.named_parameters():
                if param.grad is not None:
                    accumulated[name] += (param.grad.abs() * param.data.abs()).detach()

            count += 1

        # Average
        for name in accumulated:
            accumulated[name] /= max(count, 1)

        return accumulated

    def _differentiable_divergence(self, activations: List[Tensor]) -> Tensor:
        """Compute total flow divergence as a differentiable scalar."""
        eps = self.flow_div.epsilon
        total = torch.tensor(0.0, device=activations[0].device)

        for l in range(1, len(activations) - 1):
            h_prev = activations[l - 1].flatten(1)
            h_curr = activations[l].flatten(1)
            h_next = activations[l + 1].flatten(1)

            velocity = h_curr - h_prev
            acceleration = h_next - 2 * h_curr + h_prev

            h_norm = h_curr.norm(dim=1, keepdim=True) + eps
            vel_norm = velocity.norm(dim=1, keepdim=True) + eps
            acc_norm = acceleration.norm(dim=1, keepdim=True) + eps

            rel_acc = acc_norm / h_norm
            rel_vel = vel_norm / h_norm
            cos_sim = (acceleration * velocity).sum(dim=1, keepdim=True) / (
                acc_norm * vel_norm + eps
            )

            div_l = (rel_acc * rel_vel * cos_sim).mean()
            total = total + div_l

        return total
