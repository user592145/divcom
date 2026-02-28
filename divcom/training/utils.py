"""Training utility functions: seeding, optimizer/scheduler factories."""

from __future__ import annotations

import os
import random
from typing import Any

import numpy as np
import torch
import torch.nn as nn


def set_seed(seed: int = 42) -> None:
    """Set deterministic seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed)


def get_optimizer(
    model: nn.Module, name: str = "adamw", lr: float = 1e-3, weight_decay: float = 1e-4, **kwargs
) -> torch.optim.Optimizer:
    """Create optimizer from name."""
    optimizers = {
        "adam": torch.optim.Adam,
        "adamw": torch.optim.AdamW,
        "sgd": torch.optim.SGD,
    }
    opt_cls = optimizers.get(name.lower())
    if opt_cls is None:
        raise ValueError(f"Unknown optimizer: {name}")

    params = {"lr": lr, "weight_decay": weight_decay}
    if name.lower() == "sgd":
        params["momentum"] = kwargs.get("momentum", 0.9)

    return opt_cls(model.parameters(), **params)


def get_scheduler(
    optimizer: torch.optim.Optimizer, name: str = "cosine", epochs: int = 100, **kwargs
) -> torch.optim.lr_scheduler._LRScheduler:
    """Create LR scheduler from name."""
    schedulers = {
        "cosine": lambda: torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs),
        "step": lambda: torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=kwargs.get("step_size", 30), gamma=kwargs.get("gamma", 0.1)
        ),
        "plateau": lambda: torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, patience=kwargs.get("patience", 5)
        ),
    }
    factory = schedulers.get(name.lower())
    if factory is None:
        raise ValueError(f"Unknown scheduler: {name}")
    return factory()
