"""Uniform quantization with per-layer mixed precision."""

from __future__ import annotations

import logging
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
from torch import Tensor

logger = logging.getLogger(__name__)


class UniformQuantizer:
    """Per-layer uniform quantization with divergence-aware bit allocation."""

    def __init__(self, symmetric: bool = False) -> None:
        """Args:
            symmetric: If True, use symmetric quantization (α = -β).
        """
        self.symmetric = symmetric

    def quantize(
        self,
        model: nn.Module,
        bit_config: Dict[str, int],
        sensitivities: Optional[Dict[str, float]] = None,
    ) -> nn.Module:
        """Apply quantization to model weights.

        Args:
            model: Model to quantize.
            bit_config: Layer name -> bit-width.
            sensitivities: Layer name -> sensitivity (for range selection).
        Returns:
            Quantized model (modified in-place).
        """
        quantized_info: Dict[str, Dict] = {}

        for name, module in model.named_modules():
            if name not in bit_config:
                continue
            if not hasattr(module, "weight") or module.weight is None:
                continue

            bits = bit_config[name]
            sensitivity = (sensitivities or {}).get(name, 0.5)

            # Compute quantization parameters
            alpha, beta = self._compute_range(module.weight.data, bits, sensitivity)
            scale = (beta - alpha) / (2 ** bits - 1)
            zero_point = round((-alpha / scale).item()) if scale > 0 else 0

            module.weight.data = self._quantize_weight(
                module.weight.data, alpha, beta, scale, bits)

        # Log summary
        total_bits = sum(info["bits"] for info in quantized_info.values())
        avg_bits = total_bits / max(len(quantized_info), 1)
        logger.info(
            f"DAAQ: Quantized {len(quantized_info)} layers, "
            f"avg bits = {avg_bits:.2f}"
        )

        # Store quantization metadata on model
        model._quantization_config = quantized_info
        return model

    def _compute_range(
        self, weight: Tensor, bits: int, sensitivity: float
    ) -> Tuple[float, float]:
        """Compute clipping range [α, β] based on sensitivity."""
        if self.symmetric:
            abs_max = weight.abs().max().item()
            margin = 1.0 + 0.5 * sensitivity
            beta = abs_max * margin
            alpha = -beta
        else:
            w_min = weight.min().item()
            w_max = weight.max().item()
            margin = 0.5 * sensitivity * (w_max - w_min)
            alpha = w_min - margin * 0.1
            beta = w_max + margin * 0.1

        return alpha, beta

    @staticmethod
    def _quantize_weight(
        weight: Tensor, alpha: float, beta: float, scale: float, bits: int
    ) -> Tensor:
        """Quantize weight to integers."""
        if scale <= 0 or bits < 1:
            return weight

        clamped = weight.clamp(alpha, beta)
        quantized = ((clamped - alpha) / scale).round()
        quantized = quantized.clamp(0, 2 ** bits - 1)
        return quantized * scale + alpha
