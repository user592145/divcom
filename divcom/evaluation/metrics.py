"""Comprehensive model evaluation metrics."""

from __future__ import annotations

import time
from typing import Any, Dict, Optional

import torch
import torch.nn as nn
from torch import Tensor
from torch.utils.data import DataLoader


class ModelEvaluator:
    """Evaluates model on standard compression metrics."""

    def __init__(self, device: str = "cuda") -> None:
        self.device = device if torch.cuda.is_available() else "cpu"

    def evaluate(
        self,
        model: nn.Module,
        val_loader: DataLoader,
        input_shape: tuple = (1, 3, 32, 32),
    ) -> Dict[str, Any]:
        """Run full evaluation suite.

        Args:
            model: Model to evaluate.
            val_loader: Validation data.
            input_shape: Input tensor shape for FLOPs/latency estimation.

        Returns:
            Dict with all metrics.
        """
        model = model.to(self.device).eval()

        return {
            "accuracy": self.accuracy(model, val_loader),
            "total_params": self.count_parameters(model),
            "nonzero_params": self.count_nonzero_parameters(model),
            "sparsity": self.sparsity(model),
            "memory_mb": self.memory_footprint(model),
            "effective_bits": self.effective_bitwidth(model),
            "latency_ms": self.inference_latency(model, input_shape),
        }

    @torch.no_grad()
    def accuracy(self, model: nn.Module, val_loader: DataLoader) -> float:
        """Top-1 accuracy."""
        model.eval()
        correct = total = 0
        for inputs, targets in val_loader:
            inputs, targets = inputs.to(self.device), targets.to(self.device)
            outputs = model(inputs)
            _, pred = outputs.max(1)
            correct += pred.eq(targets).sum().item()
            total += targets.size(0)
        return correct / max(total, 1)

    @staticmethod
    def count_parameters(model: nn.Module) -> int:
        """Total number of parameters."""
        return sum(p.numel() for p in model.parameters())

    @staticmethod
    def count_nonzero_parameters(model: nn.Module) -> int:
        """Number of non-zero parameters."""
        return sum((p != 0).sum().item() for p in model.parameters())

    def sparsity(self, model: nn.Module) -> float:
        """Fraction of zero-valued parameters."""
        total = self.count_parameters(model)
        nonzero = self.count_nonzero_parameters(model)
        return 1.0 - (nonzero / max(total, 1))

    @staticmethod
    def memory_footprint(model: nn.Module) -> float:
        """Model memory in MB (parameter storage only)."""
        total_bytes = 0
        for p in model.parameters():
            total_bytes += p.numel() * p.element_size()
        return total_bytes / (1024 * 1024)

    @staticmethod
    def effective_bitwidth(model: nn.Module) -> float:
        """Average effective bit-width (if quantization config exists)."""
        if hasattr(model, "_quantization_config"):
            config = model._quantization_config
            if config:
                bits = [v["bits"] for v in config.values()]
                return sum(bits) / len(bits)
        # Default: 32-bit float
        return 32.0

    @torch.no_grad()
    def inference_latency(
        self, model: nn.Module, input_shape: tuple, num_runs: int = 50, warmup: int = 10
    ) -> float:
        """Average inference latency in milliseconds."""
        model.eval()
        dummy = torch.randn(*input_shape, device=self.device)

        # Warmup
        for _ in range(warmup):
            model(dummy)

        if self.device == "cuda":
            torch.cuda.synchronize()

        start = time.perf_counter()
        for _ in range(num_runs):
            model(dummy)

        if self.device == "cuda":
            torch.cuda.synchronize()

        elapsed = (time.perf_counter() - start) / num_runs * 1000
        return round(elapsed, 3)
