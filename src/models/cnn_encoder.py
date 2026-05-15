from __future__ import annotations

import torch
import torch.nn as nn


class MNISTCNNEncoder(nn.Module):
    def __init__(self, output_dim: int = 64, in_channels: int = 1, conv_channels=None):
        super().__init__()
        conv_channels = conv_channels or [16, 32, 64]

        layers = []
        c_in = in_channels
        for i, c_out in enumerate(conv_channels):
            layers.append(nn.Conv2d(c_in, c_out, kernel_size=3, padding=1))
            layers.append(nn.ReLU(inplace=True))
            if i in (0, 1):
                layers.append(nn.MaxPool2d(2))
            c_in = c_out

        self.features = nn.Sequential(*layers)
        self.gap = nn.AdaptiveAvgPool2d((1, 1))
        self.proj = nn.Linear(conv_channels[-1], output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.features(x)
        h = self.gap(h).flatten(1)
        return self.proj(h)
