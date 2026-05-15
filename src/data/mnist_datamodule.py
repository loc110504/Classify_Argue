from __future__ import annotations

from typing import Tuple

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms


def _build_transform(cfg):
    t = [transforms.ToTensor()]
    if cfg.data.normalize:
        t.append(transforms.Normalize(mean=cfg.data.mean, std=cfg.data.std))
    return transforms.Compose(t)


def load_mnist_datasets(cfg, seed: int):
    transform = _build_transform(cfg)
    full_train = datasets.MNIST(root=cfg.data.root, train=True, download=True, transform=transform)
    test = datasets.MNIST(root=cfg.data.root, train=False, download=True, transform=transform)

    targets = np.array(full_train.targets)
    indices = np.arange(len(full_train))

    train_idx, val_idx = train_test_split(
        indices,
        test_size=cfg.data.train_val_split.val_ratio,
        random_state=seed,
        stratify=targets if cfg.data.train_val_split.stratified else None,
    )

    train_set = Subset(full_train, train_idx.tolist())
    val_set = Subset(full_train, val_idx.tolist())
    return train_set, val_set, test


def build_dataloaders(cfg, train_dataset, val_dataset, test_dataset) -> Tuple[DataLoader, DataLoader, DataLoader]:
    pin = bool(cfg.training.pin_memory)
    workers = int(cfg.training.num_workers)

    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.training.batch_size,
        shuffle=True,
        num_workers=workers,
        pin_memory=pin,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=cfg.evaluation.batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=pin,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=cfg.evaluation.batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=pin,
    )
    return train_loader, val_loader, test_loader
