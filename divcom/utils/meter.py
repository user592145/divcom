"""Metric tracking utilities."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Mapping


@dataclass
class AverageMeter:
    """Track average and current value for a scalar metric."""

    name: str
    fmt: str = ".4f"
    val: float = 0.0
    avg: float = 0.0
    sum: float = 0.0
    count: int = 0

    def reset(self) -> None:
        self.val = 0.0
        self.avg = 0.0
        self.sum = 0.0
        self.count = 0

    def update(self, val: float, n: int = 1) -> None:
        self.val = float(val)
        self.sum += float(val) * n
        self.count += n
        self.avg = self.sum / self.count if self.count else 0.0

    def __str__(self) -> str:
        return f"{self.name} {self.val:{self.fmt}} ({self.avg:{self.fmt}})"


@dataclass
class MetricTracker:
    """Track multiple named metrics."""

    meters: Dict[str, AverageMeter] = field(default_factory=dict)

    def reset(self) -> None:
        for meter in self.meters.values():
            meter.reset()

    def update(self, metrics: Mapping[str, float], n: int = 1) -> None:
        for name, value in metrics.items():
            meter = self.meters.get(name)
            if meter is None:
                meter = AverageMeter(name=name)
                self.meters[name] = meter
            meter.update(value, n=n)

    def averages(self) -> Dict[str, float]:
        return {name: meter.avg for name, meter in self.meters.items()}


__all__ = ["AverageMeter", "MetricTracker"]
