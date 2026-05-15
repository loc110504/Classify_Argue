"""Argumentation semantics operators for Deep Arguing.

Conventions follow project specs:
- A[i, j] is the edge from node i to node j.
- Incoming influence is aggregated as S @ A.
"""

from __future__ import annotations

import torch


def run_argumentation_semantics(
    b_prime: torch.Tensor,
    b_new: torch.Tensor,
    A_cb: torch.Tensor,
    A_new: torch.Tensor,
    reasoning_steps: int,
) -> torch.Tensor:
    """Run iterative differentiable argumentation semantics.

    Args:
        b_prime: Base scores for casebase+target nodes, shape [N].
        b_new: Base score for each new sample, shape [B].
        A_cb: Internal graph among casebase+target nodes, shape [N, N].
        A_new: New-case to graph interactions, shape [B, N].
        reasoning_steps: Number of semantics iterations.

    Returns:
        Final strengths S_final with shape [B, N].
    """
    if b_prime.dim() != 1:
        raise ValueError(f"b_prime must be 1D [N], got shape={tuple(b_prime.shape)}")
    if b_new.dim() != 1:
        raise ValueError(f"b_new must be 1D [B], got shape={tuple(b_new.shape)}")
    if A_cb.dim() != 2 or A_cb.shape[0] != A_cb.shape[1]:
        raise ValueError(f"A_cb must be square [N, N], got shape={tuple(A_cb.shape)}")
    if A_new.dim() != 2:
        raise ValueError(f"A_new must be 2D [B, N], got shape={tuple(A_new.shape)}")

    B = b_new.shape[0]
    N = b_prime.shape[0]

    if A_cb.shape != (N, N):
        raise ValueError(
            f"A_cb shape mismatch: expected {(N, N)}, got {tuple(A_cb.shape)}"
        )
    if A_new.shape != (B, N):
        raise ValueError(
            f"A_new shape mismatch: expected {(B, N)}, got {tuple(A_new.shape)}"
        )
    if reasoning_steps < 0:
        raise ValueError(f"reasoning_steps must be >= 0, got {reasoning_steps}")

    # Initialize strengths and inject irrelevance effect from new sample.
    S = b_prime.unsqueeze(0).expand(B, N)
    S = torch.relu(S + b_new.unsqueeze(1) * A_new)

    # Iterative fixed-step semantics update.
    b_row = b_prime.unsqueeze(0)
    for _ in range(reasoning_steps):
        aggregation = S @ A_cb
        S = torch.relu(b_row + aggregation)

    return S
