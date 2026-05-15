from __future__ import annotations

import torch


def exceptionality_pairwise(
    z_a: torch.Tensor,
    z_b: torch.Tensor,
    alpha: float,
    clamp_diff: bool = True,
    clip_value: float = 30.0,
) -> torch.Tensor:
    diff = z_a[:, None, :] - z_b[None, :, :]
    scaled = alpha * diff
    if clamp_diff:
        scaled = torch.clamp(scaled, min=-clip_value, max=clip_value)
    score = torch.sigmoid(scaled) * 2.0 - 1.0
    score = score.mean(dim=-1)
    return torch.relu(score)
