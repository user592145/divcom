"""ResNet wrapper"""

from __future__ import annotations

from typing import List, Optional, Tuple

import torch
import torch.nn as nn
from torch import Tensor


class DivComResNet(nn.Module):
    """ResNet wrapper for DivCom."""

    def __init__(
        self,
        depth: int = 50,
        num_classes: int = 10,
        pretrained: bool = False,
        in_channels: int = 3,
    ) -> None:
        super().__init__()
        import torchvision.models as models

        # Build base ResNet
        model_fn = {
            18: models.resnet18,
            34: models.resnet34,
            50: models.resnet50,
            101: models.resnet101,
        }.get(depth)
        if model_fn is None:
            raise ValueError(f"Unsupported ResNet depth: {depth}")

        weights = "DEFAULT" if pretrained else None
        base = model_fn(weights=weights)

        self.stem = nn.Sequential(
            base.conv1, base.bn1, base.relu, base.maxpool
        )

        self.layer1 = base.layer1
        self.layer2 = base.layer2
        self.layer3 = base.layer3
        self.layer4 = base.layer4

        self.avgpool = base.avgpool
        self.fc = nn.Linear(base.fc.in_features, num_classes)

        if num_classes <= 100:
            self.stem = nn.Sequential(
                nn.Conv2d(in_channels, 64, kernel_size=3, stride=1, padding=1, bias=False),
                nn.BatchNorm2d(64),
                nn.ReLU(inplace=True),
            )

    def forward(self, x: Tensor) -> Tensor:
        """Standard forward pass."""
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x

    def forward_with_activations(
        self, x: Tensor
    ) -> Tuple[Tensor, List[Tensor]]:
        """Forward pass that also returns intermediate activations.

        Returns:
            Tuple of (logits, activations_list) where activations_list
            contains tensors at each stage boundary.
        """
        activations: List[Tensor] = []

        h = self.stem(x)
        activations.append(h)

        h = self.layer1(h)
        activations.append(h)

        h = self.layer2(h)
        activations.append(h)

        h = self.layer3(h)
        activations.append(h)

        h = self.layer4(h)
        activations.append(h)

        h = self.avgpool(h)
        h = torch.flatten(h, 1)
        activations.append(h)

        logits = self.fc(h)
        return logits, activations


def build_resnet(config) -> DivComResNet:
    """Factory function to build ResNet from config."""
    return DivComResNet(
        depth=config.get("depth", 50),
        num_classes=config.get("num_classes", 10),
        pretrained=config.get("pretrained", False),
    )
