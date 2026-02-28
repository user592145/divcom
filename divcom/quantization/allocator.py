"""Bit allocation via closed-form solution."""

from __future__ import annotations

import math
from typing import Dict

import torch


class BitAllocator:
    """Computes optimal per-layer bit-widths from sensitivity scores."""

    def __init__(self, b_min: int = 2, b_max: int = 8) -> None:
        """Args:
            b_min: Minimum allowed bit-width.
            b_max: Maximum allowed bit-width.
        """
        self.b_min = b_min
        self.b_max = b_max

    def allocate(
        self, sensitivities: Dict[str, float], target_bits: float
    ) -> Dict[str, int]:
        """Compute per-layer bit-widths.

        Args:
            sensitivities: Layer name -> normalized sensitivity score.
            target_bits: Target average bit-width across layers.

        Returns:
            Dict mapping layer name -> assigned bit-width (integer).
        """
        if not sensitivities:
            return {}

        names = list(sensitivities.keys())
        scores = [max(sensitivities[n], 1e-10) for n in names]
        L = len(scores)

        # Geometric mean of sensitivities
        log_sum = sum(math.log2(s) for s in scores)
        log_geo_mean = log_sum / L

        # Closed-form: b_l = b_target + log2(S_l / geo_mean(S))
        raw_bits: Dict[str, float] = {}
        for name, s in zip(names, scores):
            b = target_bits + (math.log2(s) - log_geo_mean)
            raw_bits[name] = b

        # Clip and round
        bit_config: Dict[str, int] = {}
        for name, b in raw_bits.items():
            b_clipped = max(self.b_min, min(self.b_max, round(b)))
            bit_config[name] = b_clipped

        # Verify average
        avg = sum(bit_config.values()) / max(len(bit_config), 1)
        if abs(avg - target_bits) > 1.0:
            bit_config = self._adjust_to_target(bit_config, raw_bits, target_bits)

        return bit_config

    def _adjust_to_target(
        self,
        bit_config: Dict[str, int],
        raw_bits: Dict[str, float],
        target: float,
    ) -> Dict[str, int]:
        """Post-hoc adjustment to bring average closer to target."""
        names = list(bit_config.keys())
        current_avg = sum(bit_config.values()) / len(names)

        if current_avg > target:
            sorted_names = sorted(names, key=lambda n: raw_bits[n])
            for name in sorted_names:
                if bit_config[name] > self.b_min:
                    bit_config[name] -= 1
                    new_avg = sum(bit_config.values()) / len(names)
                    if new_avg <= target:
                        break
        else:
            sorted_names = sorted(names, key=lambda n: raw_bits[n], reverse=True)
            for name in sorted_names:
                if bit_config[name] < self.b_max:
                    bit_config[name] += 1
                    new_avg = sum(bit_config.values()) / len(names)
                    if new_avg >= target:
                        break

        return bit_config
