import pytest
import torch

from divcom.models.resnet import DivComResNet
from divcom.models.vit import DivComViT


class TestDivComResNet:

    def test_forward_shape(self):
        model = DivComResNet(depth=18, num_classes=10)
        x = torch.randn(2, 3, 32, 32)
        out = model(x)
        assert out.shape == (2, 10)

    def test_forward_with_activations_returns_list(self):
        model = DivComResNet(depth=18, num_classes=10)
        x = torch.randn(2, 3, 32, 32)
        logits, acts = model.forward_with_activations(x)
        assert logits.shape == (2, 10)
        assert len(acts) == 6

    def test_activations_have_correct_batch_dim(self):
        model = DivComResNet(depth=18, num_classes=10)
        x = torch.randn(4, 3, 32, 32)
        _, acts = model.forward_with_activations(x)
        for a in acts:
            assert a.shape[0] == 4

    def test_enough_activations_for_divergence(self):
        """Need >= 3 activations for finite differences."""
        model = DivComResNet(depth=18, num_classes=10)
        x = torch.randn(2, 3, 32, 32)
        _, acts = model.forward_with_activations(x)
        assert len(acts) >= 3


class TestDivComViT:

    def test_forward_shape(self):
        model = DivComViT(image_size=32, patch_size=4, num_classes=10, dim=128, depth=4, heads=4)
        x = torch.randn(2, 3, 32, 32)
        out = model(x)
        assert out.shape == (2, 10)

    def test_forward_with_activations(self):
        model = DivComViT(image_size=32, patch_size=4, num_classes=10, dim=128, depth=4, heads=4)
        x = torch.randn(2, 3, 32, 32)
        logits, acts = model.forward_with_activations(x)
        assert logits.shape == (2, 10)
        assert len(acts) == 6

    def test_enough_activations_for_divergence(self):
        model = DivComViT(image_size=32, patch_size=4, num_classes=10, dim=64, depth=3, heads=2)
        x = torch.randn(2, 3, 32, 32)
        _, acts = model.forward_with_activations(x)
        assert len(acts) >= 3
