"""Dataset loading utilities."""

from __future__ import annotations

from typing import Tuple

import torch
from torch.utils.data import DataLoader

import torchvision
import torchvision.transforms as T


def get_dataloader(
    dataset: str = "cifar10",
    root: str = "./data",
    batch_size: int = 128,
    num_workers: int = 4,
    train: bool = True,
) -> DataLoader:
    """Create a DataLoader for standard datasets.

    Args:
        dataset: 'cifar10', 'cifar100', 'imagenet', etc.
        root: Data root directory.
        batch_size: Batch size.
        num_workers: Number of data loading workers.
        train: Whether to load training or test split.

    Returns:
        DataLoader instance.
    """
    if dataset == "cifar10":
        transform = _cifar_transform(train)
        ds = torchvision.datasets.CIFAR10(
            root=root, train=train, download=True, transform=transform
        )
    elif dataset == "cifar100":
        transform = _cifar_transform(train)
        ds = torchvision.datasets.CIFAR100(
            root=root, train=train, download=True, transform=transform
        )
    elif dataset == "imagenet":
        transform = _imagenet_transform(train)
        split = "train" if train else "val"
        ds = torchvision.datasets.ImageNet(
            root=root, split=split, transform=transform
        )
    else:
        raise ValueError(f"Unknown dataset: {dataset}")

    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=train,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=train,
    )


def _cifar_transform(train: bool) -> T.Compose:
    if train:
        return T.Compose([
            T.RandomCrop(32, padding=4),
            T.RandomHorizontalFlip(),
            T.ToTensor(),
            T.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
        ])
    return T.Compose([
        T.ToTensor(),
        T.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
    ])


def _imagenet_transform(train: bool) -> T.Compose:
    if train:
        return T.Compose([
            T.RandomResizedCrop(224),
            T.RandomHorizontalFlip(),
            T.ToTensor(),
            T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ])
    return T.Compose([
        T.Resize(256),
        T.CenterCrop(224),
        T.ToTensor(),
        T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])
