from __future__ import annotations

import torch
import torch.nn as nn


def _mlp(input_dim: int, hidden_dims, output_dim: int, final_activation: str = "none") -> nn.Sequential:
    layers = []
    d = input_dim
    for h in hidden_dims:
        layers.extend([nn.Linear(d, h), nn.ReLU(inplace=True)])
        d = h
    layers.append(nn.Linear(d, output_dim))
    if final_activation == "sigmoid":
        layers.append(nn.Sigmoid())
    return nn.Sequential(*layers)


class BaseScoreNet(nn.Module):
    def __init__(self, input_dim=64, hidden_dims=None):
        super().__init__()
        hidden_dims = hidden_dims or [64, 64, 64]
        self.net = _mlp(input_dim, hidden_dims, 1, final_activation="sigmoid")

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.net(h).squeeze(-1)


class EdgeWeightNet(nn.Module):
    def __init__(self, input_dim=64, hidden_dims=None, output_dim=128):
        super().__init__()
        hidden_dims = hidden_dims or [64, 64, 64]
        self.net = _mlp(input_dim, hidden_dims, output_dim, final_activation="none")

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.net(h)
