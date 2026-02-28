"""Component registry for pluggable architecture."""

from __future__ import annotations

from typing import Any, Callable, Dict, Optional, Type


class Registry:
    """A named registry that maps string keys to classes/factories.

    Usage:
        DIVERGENCE_METRICS = Registry("divergence_metrics")

        @DIVERGENCE_METRICS.register("flow")
        class FlowDivergence: ...

        metric = DIVERGENCE_METRICS.build("flow", **kwargs)
    """

    def __init__(self, name: str) -> None:
        self.name = name
        self._registry: Dict[str, Any] = {}

    def register(self, key: str) -> Callable:
        """Decorator to register a class or function."""
        def decorator(cls_or_fn: Any) -> Any:
            if key in self._registry:
                raise KeyError(f"'{key}' already registered in {self.name}")
            self._registry[key] = cls_or_fn
            return cls_or_fn
        return decorator

    def build(self, key: str, **kwargs: Any) -> Any:
        """Instantiate a registered component."""
        if key not in self._registry:
            raise KeyError(
                f"'{key}' not found in {self.name}. Available: {list(self._registry.keys())}"
            )
        return self._registry[key](**kwargs)

    def get(self, key: str) -> Any:
        """Get registered class without instantiation."""
        return self._registry[key]

    def keys(self):
        return self._registry.keys()

    def __contains__(self, key: str) -> bool:
        return key in self._registry

    def __repr__(self) -> str:
        return f"Registry(name={self.name}, keys={list(self._registry.keys())})"
