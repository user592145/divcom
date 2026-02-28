"""Divergence-Aligned Knowledge Distillation (DAD)."""

from divcom.distillation.loss import DADLoss
from divcom.distillation.weighting import DivergenceWeightController
from divcom.distillation.trainer import DADTrainer

__all__ = ["DADLoss", "DivergenceWeightController", "DADTrainer"]
