import pytest
import torch
import torch.nn as nn

from divcom.divergence.flow import FlowDivergence
from divcom.divergence.alignment import DivergenceAligner


class TestFlowDivergence:
    """Tests for the core divergence metric."""

    def setup_method(self):
        self.fd = FlowDivergence(epsilon=1e-8)

    def test_requires_minimum_three_activations(self):
        acts = [torch.randn(4, 64), torch.randn(4, 64)]
        with pytest.raises(AssertionError):
            self.fd.compute_layer_divergence(acts)

    def test_output_shape_and_keys(self):
        """With 5 activations (layers 0-4), should get divergences for layers 1,2,3."""
        acts = [torch.randn(4, 64) for _ in range(5)]
        divs = self.fd.compute_layer_divergence(acts)
        assert set(divs.keys()) == {1, 2, 3}

    def test_identity_mapping_has_low_divergence(self):
        """If all activations are identical, divergence should be ~0."""
        h = torch.randn(8, 128)
        acts = [h.clone() for _ in range(5)]
        divs = self.fd.compute_layer_divergence(acts)
        for v in divs.values():
            assert abs(v) < 1e-5

    def test_linear_trajectory_has_zero_acceleration(self):
        """If activations change linearly (constant velocity), acceleration = 0."""
        h0 = torch.randn(4, 64)
        step = torch.randn(4, 64) * 0.1
        acts = [h0 + i * step for i in range(5)]
        divs = self.fd.compute_layer_divergence(acts)
        for v in divs.values():
            assert abs(v) < 1e-4

    def test_large_nonlinear_change_has_high_divergence(self):
        """Layers with abrupt nonlinear changes should have higher divergence."""
        acts = [torch.randn(4, 64) * (0.1 if i != 2 else 10.0) for i in range(5)]
        divs = self.fd.compute_layer_divergence(acts)
        assert any(abs(v) > 1e-3 for v in divs.values())

    def test_cumulative_profile_normalized(self):
        divs = {1: 0.5, 2: 1.0, 3: 0.3, 4: 0.2}
        profile = self.fd.cumulative_profile(divs)
        assert len(profile) == 4
        assert abs(profile[-1].item() - 1.0) < 1e-6 
        for i in range(1, len(profile)):
            assert profile[i] >= profile[i - 1] - 1e-7

    def test_cumulative_profile_empty(self):
        profile = self.fd.cumulative_profile({})
        assert len(profile) == 0

    def test_multidimensional_activations(self):
        """Should handle conv-style activations (B, C, H, W)."""
        acts = [torch.randn(2, 64, 8, 8) for _ in range(4)]
        divs = self.fd.compute_layer_divergence(acts)
        assert len(divs) == 2


class TestDivergenceAligner:
    """Tests for layer alignment mapping."""

    def setup_method(self):
        self.aligner = DivergenceAligner()

    def test_same_depth_identity_alignment(self):
        """Same-depth models should align layer i → layer i."""
        profile = torch.tensor([0.25, 0.5, 0.75, 1.0])
        alignment = self.aligner.compute_alignment(profile, profile)
        for s_idx, t_idx in alignment.items():
            assert s_idx == t_idx

    def test_different_depth_alignment(self):
        """Student with fewer layers should still map to nearest teacher layers."""
        teacher_profile = torch.tensor([0.2, 0.4, 0.6, 0.8, 1.0])
        student_profile = torch.tensor([0.33, 0.66, 1.0])
        alignment = self.aligner.compute_alignment(teacher_profile, student_profile)
        assert len(alignment) == 3
        for t_idx in alignment.values():
            assert 0 <= t_idx < 5

    def test_alignment_weights_sum_reasonable(self):
        divs = {1: 0.5, 2: 1.0, 3: 0.3}
        weights = self.aligner.compute_alignment_weights(divs)
        assert len(weights) == 3
        for w in weights.values():
            assert w > 0
