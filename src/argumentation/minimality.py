from __future__ import annotations

import torch


def smooth_min(values: torch.Tensor, temperature: float, dim: int = -1, clamp: bool = True) -> torch.Tensor:
    out = -temperature * torch.logsumexp(-values / temperature, dim=dim)
    if clamp:
        out = torch.clamp(out, min=0.0, max=1.0)
    return out


def compute_wc_matrix(exc: torch.Tensor, labels: torch.Tensor, edge_type: str, temperature: float) -> torch.Tensor:
    n = exc.size(0)
    wc = torch.zeros_like(exc)

    for i in range(n):
        if edge_type == "attack":
            s_idx = torch.where(labels == labels[i])[0]
        elif edge_type == "support":
            s_idx = torch.arange(n, device=exc.device)
        else:
            raise ValueError(f"Unknown edge_type: {edge_type}")

        for j in range(n):
            if i == j:
                continue
            wm = 1.0 - torch.minimum(exc[i, s_idx], exc[s_idx, j])
            min_part = smooth_min(wm, temperature=temperature, dim=0)
            wc[i, j] = torch.minimum(exc[i, j], min_part)

    wc.fill_diagonal_(0.0)
    return wc
