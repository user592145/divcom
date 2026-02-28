"""Adaptive pruning schedule."""

from __future__ import annotations


class AdaptivePruningSchedule:
    """Non-linear pruning rate schedule.

    At iteration t, the pruning rate is p_t = p_0 * (1 + t/T)^alpha.

    With alpha > 1 (convex): slow start, aggressive later — good default.
    With alpha < 1 (concave): fast start, conservative later — for fragile models.
    With alpha = 1 (linear): constant acceleration — baseline.
    """

    def __init__(self, p0: float, T: int, alpha: float = 1.5) -> None:
        """Args:
            p0: Initial pruning rate (fraction of weights to consider at t=1).
            T: Total number of pruning iterations.
            alpha: Schedule curvature. Recommended range: [0.5, 2.0].
        """
        assert 0 < p0 < 1, f"p0 must be in (0,1), got {p0}"
        assert T > 0, f"T must be positive, got {T}"
        assert 0.5 <= alpha <= 2.0, f"alpha should be in [0.5, 2.0], got {alpha}"

        self.p0 = p0
        self.T = T
        self.alpha = alpha

    def rate(self, t: int) -> float:
        """Compute pruning rate at iteration t.

        Args:
            t: Current iteration (1-indexed).

        Returns:
            Fraction of total weights to prune (cumulative).
        """
        p = self.p0 * (1 + t / self.T) ** self.alpha
        return min(p, 0.99)
