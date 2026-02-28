"""Visualization helpers for training metrics."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

import matplotlib.pyplot as plt


def plot_history(
    history: Mapping[str, Sequence[float]],
    out_path: str,
    title: str | None = None,
    xlabel: str = "Epoch",
    ylabel: str = "Value",
) -> None:
    """Plot training history from a dict of metric lists."""
    if not history:
        raise ValueError("History is empty.")

    fig, ax = plt.subplots(figsize=(8, 5))
    for name, values in history.items():
        ax.plot(list(values), label=name)

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title)
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.6)
    ax.legend()

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_series(
    values: Sequence[float],
    out_path: str,
    label: str = "metric",
    title: str | None = None,
    xlabel: str = "Step",
    ylabel: str = "Value",
) -> None:
    """Plot a single metric series."""
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(list(values), label=label)

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title)
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.6)
    ax.legend()

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


__all__ = ["plot_history", "plot_series"]
