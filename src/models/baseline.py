from __future__ import annotations

import torch
import torch.nn as nn

from .cnn_encoder import MNISTCNNEncoder


class BaselineCNN(nn.Module):
    def __init__(self, num_classes: int = 10, feature_dim: int = 64):
        super().__init__()
        self.encoder = MNISTCNNEncoder(output_dim=feature_dim)
        self.cls = nn.Linear(feature_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.cls(self.encoder(x))
