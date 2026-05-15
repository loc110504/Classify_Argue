from __future__ import annotations

import torch

from .exceptionality import exceptionality_pairwise
from .minimality import compute_wc_matrix


def build_A_cb(z_prime: torch.Tensor, labels_prime: torch.Tensor, alpha: float, temperature: float) -> torch.Tensor:
    exc = exceptionality_pairwise(z_prime, z_prime, alpha=alpha)
    wc_support = compute_wc_matrix(exc, labels_prime, "support", temperature)
    wc_attack = compute_wc_matrix(exc, labels_prime, "attack", temperature)

    same_label = labels_prime[:, None] == labels_prime[None, :]
    a_cb = torch.where(same_label, wc_support, -wc_attack)
    a_cb.fill_diagonal_(0.0)
    return a_cb


def build_A_new(z_new: torch.Tensor, z_prime: torch.Tensor, alpha: float) -> torch.Tensor:
    exc_new = exceptionality_pairwise(z_new, z_prime, alpha=alpha)
    irrelevance = 1.0 - exc_new
    a_new = -irrelevance
    return torch.clamp(a_new, min=-1.0, max=0.0)
