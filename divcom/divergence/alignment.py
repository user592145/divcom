"""Divergence-based layer alignment for teacher-student matching."""

from __future__ import annotations

from typing import Dict

import torch
from torch import Tensor

from divcom.divergence.flow import FlowDivergence


class DivergenceAligner:
    """Aligns student layers to teacher layers via cumulative divergence profiles."""

    def __init__(self, flow_divergence: FlowDivergence | None = None) -> None:
        self.flow_div = flow_divergence or FlowDivergence()

    def compute_alignment(
        self,
        teacher_profile: Tensor,
        student_profile: Tensor,
    ) -> Dict[int, int]:
        """Compute layer alignment mapping π: student_layer -> teacher_layer.

        For each student layer l, finds the teacher layer k whose normalized
        cumulative divergence is closest:

            π(l) = argmin_k |C_S(l)/C_S(L_S) - C_T(k)/C_T(L_T)|

        Args:
            teacher_profile: Normalized cumulative divergence of teacher, shape (L_T,).
            student_profile: Normalized cumulative divergence of student, shape (L_S,).

        Returns:
            Dict mapping student layer index -> teacher layer index.
        """
        alignment: Dict[int, int] = {}

        for s_idx in range(len(student_profile)):
            s_val = student_profile[s_idx]
            # Find nearest teacher layer in cumulative divergence space
            diffs = (teacher_profile - s_val).abs()
            t_idx = diffs.argmin().item()
            alignment[s_idx] = int(t_idx)

        return alignment

    def compute_alignment_weights(
        self,
        teacher_divergences: Dict[int, float],
        lambda_transition: float = 0.1,
    ) -> Dict[int, float]:
        """Compute importance weights for each teacher layer in the DAD loss.

        w_l = D_{T,l} / sum(D_T) + lambda * |D_{T,l+1} - D_{T,l-1}|

        Args:
            teacher_divergences: Layer index -> divergence value.
            lambda_transition: Weight for the transition detection term.

        Returns:
            Dict mapping layer index -> importance weight.
        """
        sorted_keys = sorted(teacher_divergences.keys())
        total = sum(teacher_divergences.values()) + 1e-8
        weights: Dict[int, float] = {}

        for i, key in enumerate(sorted_keys):
            base_weight = teacher_divergences[key] / total

            # Transition term: |D_{l+1} - D_{l-1}|
            if i > 0 and i < len(sorted_keys) - 1:
                prev_key = sorted_keys[i - 1]
                next_key = sorted_keys[i + 1]
                transition = abs(
                    teacher_divergences[next_key] - teacher_divergences[prev_key]
                )
            else:
                transition = 0.0

            weights[key] = base_weight + lambda_transition * transition

        return weights
