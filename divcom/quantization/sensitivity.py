"""Layer sensitivity profiling for DAAQ."""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
from torch import Tensor
from torch.utils.data import DataLoader

from divcom.divergence.flow import FlowDivergence

logger = logging.getLogger(__name__)


class LayerSensitivityProfiler:
    """Profiles per-layer quantization sensitivity using divergence and statistics."""

    def __init__(
        self,
        flow_divergence: FlowDivergence | None = None,
        device: str = "cuda",
    ) -> None:
        self.flow_div = flow_divergence or FlowDivergence()
        self.device = device

    def profile(
        self,
        model: nn.Module,
        calibration_loader: DataLoader,
        max_batches: int = 10,
    ) -> Dict[str, float]:
        """Profile sensitivity of each layer.

        Args:
            model: The model to profile.
            calibration_loader: Calibration dataset.
            max_batches: Max batches for calibration.

        Returns:
            Dict mapping layer name -> normalized sensitivity score.
        """
        model = model.to(self.device)

        # Step 1: Compute flow divergence for each layer
        div_profile = self._compute_divergence(model, calibration_loader, max_batches)

        # Step 2: Compute weight norms, activation stats, gradient norms
        weight_norms = self._compute_weight_norms(model)
        activation_stds = self._compute_activation_stats(model, calibration_loader, max_batches)
        gradient_norms = self._compute_gradient_norms(model, calibration_loader, max_batches)

        # Step 3: Compute composite sensitivity S_l = D_l * ||W||_F * σ(h) * ||∇L||
        # Map layer indices to named modules
        named_layers = self._get_quantizable_layers(model)
        sensitivities: Dict[str, float] = {}

        for idx, (name, module) in enumerate(named_layers):
            d_l = div_profile.get(idx, div_profile.get(idx + 1, 1.0))
            w_norm = weight_norms.get(name, 1.0)
            act_std = activation_stds.get(name, 1.0)
            grad_norm = gradient_norms.get(name, 1.0)

            sensitivities[name] = abs(d_l) * w_norm * act_std * grad_norm

        # Normalize
        max_s = max(sensitivities.values()) if sensitivities else 1.0
        for name in sensitivities:
            sensitivities[name] /= max_s + 1e-8

        logger.info(f"DAAQ: Profiled {len(sensitivities)} layers")
        return sensitivities

    @torch.no_grad()
    def _compute_divergence(
        self, model: nn.Module, loader: DataLoader, max_batches: int
    ) -> Dict[int, float]:
        """Average divergence profile over calibration data."""
        model.eval()
        accumulated: Dict[int, float] = {}
        count = 0

        for i, (inputs, _) in enumerate(loader):
            if i >= max_batches:
                break
            inputs = inputs.to(self.device)

            if hasattr(model, "forward_with_activations"):
                _, acts = model.forward_with_activations(inputs)
                if len(acts) >= 3:
                    divs = self.flow_div.compute_layer_divergence(acts)
                    for k, v in divs.items():
                        accumulated[k] = accumulated.get(k, 0.0) + v
                    count += 1

        for k in accumulated:
            accumulated[k] /= max(count, 1)
        return accumulated

    def _compute_weight_norms(self, model: nn.Module) -> Dict[str, float]:
        """Frobenius norm of each layer's weights."""
        norms: Dict[str, float] = {}
        for name, module in model.named_modules():
            if hasattr(module, "weight") and module.weight is not None:
                norms[name] = module.weight.data.norm("fro").item()
        return norms

    @torch.no_grad()
    def _compute_activation_stats(
        self, model: nn.Module, loader: DataLoader, max_batches: int
    ) -> Dict[str, float]:
        """Standard deviation of activations at each layer."""
        model.eval()
        hooks = []
        stats: Dict[str, List[float]] = {}

        def make_hook(name: str):
            def hook_fn(module, input, output):
                if isinstance(output, Tensor):
                    stats.setdefault(name, []).append(output.std().item())
            return hook_fn

        for name, module in model.named_modules():
            if hasattr(module, "weight") and module.weight is not None:
                hooks.append(module.register_forward_hook(make_hook(name)))

        for i, (inputs, _) in enumerate(loader):
            if i >= max_batches:
                break
            model(inputs.to(self.device))

        for h in hooks:
            h.remove()

        return {name: sum(vals) / len(vals) for name, vals in stats.items() if vals}

    def _compute_gradient_norms(
        self, model: nn.Module, loader: DataLoader, max_batches: int
    ) -> Dict[str, float]:
        """Average gradient norm at each layer."""
        model.train()
        criterion = nn.CrossEntropyLoss()
        accumulated: Dict[str, float] = {}
        count = 0

        for i, (inputs, targets) in enumerate(loader):
            if i >= max_batches:
                break
            inputs, targets = inputs.to(self.device), targets.to(self.device)
            model.zero_grad()
            loss = criterion(model(inputs), targets)
            loss.backward()

            for name, module in model.named_modules():
                if hasattr(module, "weight") and module.weight is not None and module.weight.grad is not None:
                    g = module.weight.grad.norm().item()
                    accumulated[name] = accumulated.get(name, 0.0) + g
            count += 1

        return {name: val / max(count, 1) for name, val in accumulated.items()}

    @staticmethod
    def _get_quantizable_layers(model: nn.Module):
        """Get layers that have weights (Conv, Linear, etc.)."""
        layers = []
        for name, module in model.named_modules():
            if isinstance(module, (nn.Linear, nn.Conv2d, nn.Conv1d)):
                layers.append((name, module))
        return layers
