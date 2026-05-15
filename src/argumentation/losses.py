from __future__ import annotations

import torch
import torch.nn.functional as F

from .exceptionality import exceptionality_pairwise


def target_exceptionality_loss(z_cb: torch.Tensor, z_delta: torch.Tensor, alpha: float) -> torch.Tensor:
    exc_cb_delta = exceptionality_pairwise(z_cb, z_delta, alpha=alpha)
    exc_delta_cb = exceptionality_pairwise(z_delta, z_cb, alpha=alpha)
    return F.mse_loss(exc_cb_delta, torch.ones_like(exc_cb_delta)) + F.mse_loss(
        exc_delta_cb, torch.zeros_like(exc_delta_cb)
    )


def dag_loss(A: torch.Tensor) -> torch.Tensor:
    n = A.size(0)
    return torch.trace(torch.matrix_exp(A * A)) - n


def sparsity_loss(A: torch.Tensor) -> torch.Tensor:
    n = A.size(-1)
    return A.abs().sum() / n
