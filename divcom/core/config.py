"""Configuration management with YAML loading and CLI overrides."""

from __future__ import annotations

import argparse
import copy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml


def _deep_update(base: dict, override: dict) -> dict:
    """Recursively update base dict with override dict."""
    result = copy.deepcopy(base)
    for k, v in override.items():
        if k in result and isinstance(result[k], dict) and isinstance(v, dict):
            result[k] = _deep_update(result[k], v)
        else:
            result[k] = v
    return result


def _set_nested(d: dict, dotted_key: str, value: Any) -> None:
    """Set a value in a nested dict using dot notation. e.g. 'pruning.p0' -> d['pruning']['p0']."""
    keys = dotted_key.split(".")
    for k in keys[:-1]:
        d = d.setdefault(k, {})
    # Try to cast to appropriate type
    for cast in (int, float):
        try:
            value = cast(value)
            break
        except (ValueError, TypeError):
            continue
    if value == "true":
        value = True
    elif value == "false":
        value = False
    d[keys[-1]] = value


@dataclass
class DivComConfig:
    """Typed configuration container.

    Provides dict-like and attribute-style access to a nested config tree.
    """

    _data: Dict[str, Any] = field(default_factory=dict)

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            return super().__getattribute__(name)
        data = super().__getattribute__("_data")
        if name not in data:
            raise AttributeError(f"Config has no key '{name}'")
        val = data[name]
        if isinstance(val, dict):
            return DivComConfig(_data=val)
        return val

    def __getitem__(self, key: str) -> Any:
        return self.__getattr__(key)

    def get(self, key: str, default: Any = None) -> Any:
        try:
            return self[key]
        except (AttributeError, KeyError):
            return default

    def to_dict(self) -> Dict[str, Any]:
        return copy.deepcopy(self._data)

    def __repr__(self) -> str:
        return f"DivComConfig({self._data})"


def load_config(
    path: Optional[str] = None,
    overrides: Optional[List[str]] = None,
    cli_args: Optional[argparse.Namespace] = None,
) -> DivComConfig:
    """Load config from YAML file with optional CLI overrides.

    Args:
        path: Path to YAML config file.
        overrides: List of 'key=value' strings using dot notation.
        cli_args: Parsed argparse namespace.

    Returns:
        DivComConfig instance.
    """
    data: Dict[str, Any] = {}

    if path is not None:
        with open(path) as f:
            data = yaml.safe_load(f) or {}

    if overrides:
        for item in overrides:
            if "=" not in item:
                continue
            key, val = item.split("=", 1)
            key = key.lstrip("-")
            _set_nested(data, key, val)

    return DivComConfig(_data=data)
