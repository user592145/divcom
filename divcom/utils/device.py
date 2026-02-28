"""Device selection and tensor movement helpers."""

from __future__ import annotations

from typing import Any

import torch


def get_device(preferred: str | None = None) -> torch.device:
    """Select an available device."""
    if preferred:
        pref = preferred.lower()
        if pref.startswith("cuda") and torch.cuda.is_available():
            return torch.device(pref)
        if pref in {"mps", "metal"} and torch.backends.mps.is_available():
            return torch.device("mps")
        if pref == "cpu":
            return torch.device("cpu")

    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def move_to_device(obj: Any, device: torch.device) -> Any:
    """Recursively move tensors in a batch to a device."""
    if torch.is_tensor(obj):
        return obj.to(device)
    if isinstance(obj, dict):
        return {k: move_to_device(v, device) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(move_to_device(v, device) for v in obj)
    return obj


__all__ = ["get_device", "move_to_device"]
