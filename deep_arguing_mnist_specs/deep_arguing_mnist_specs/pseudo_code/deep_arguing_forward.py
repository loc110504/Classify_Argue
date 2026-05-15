"""
Pseudo-code for Deep Arguing MNIST forward pass.
This is not intended to be copied as final production code without adapting imports/classes.
"""

import torch
import torch.nn.functional as F


def exceptionality_pairwise(z_a, z_b, alpha=100.0, clamp_diff=True, clip_value=30.0):
    """
    z_a: [M, D]
    z_b: [N, D]
    returns: [M, N]
    """
    diff = z_a[:, None, :] - z_b[None, :, :]
    scaled = alpha * diff
    if clamp_diff:
        scaled = torch.clamp(scaled, min=-clip_value, max=clip_value)
    score = torch.sigmoid(scaled) * 2.0 - 1.0
    score = score.mean(dim=-1)
    return torch.relu(score)


def smooth_min(values, temperature=0.025, dim=-1, clamp=True):
    out = -temperature * torch.logsumexp(-values / temperature, dim=dim)
    if clamp:
        out = torch.clamp(out, min=0.0, max=1.0)
    return out


def compute_wc_matrix(exc, labels, edge_type, temperature=0.025):
    """
    exc: [N, N]
    labels: [N]
    edge_type: 'support' or 'attack'
    returns wc: [N, N]
    """
    N = exc.size(0)
    wc = torch.zeros_like(exc)

    for i in range(N):
        if edge_type == "attack":
            S_idx = torch.where(labels == labels[i])[0]
        elif edge_type == "support":
            S_idx = torch.arange(N, device=exc.device)
        else:
            raise ValueError(f"Unknown edge_type: {edge_type}")

        for j in range(N):
            if i == j:
                continue

            exc_i_k = exc[i, S_idx]
            exc_k_j = exc[S_idx, j]
            wm = 1.0 - torch.minimum(exc_i_k, exc_k_j)
            min_part = smooth_min(wm, temperature=temperature, dim=0)
            wc[i, j] = torch.minimum(exc[i, j], min_part)

    wc.fill_diagonal_(0.0)
    return wc


def build_A_cb(z_prime, labels_prime, alpha=100.0, temperature=0.025):
    N = z_prime.size(0)
    exc = exceptionality_pairwise(z_prime, z_prime, alpha=alpha)

    wc_support = compute_wc_matrix(exc, labels_prime, "support", temperature)
    wc_attack = compute_wc_matrix(exc, labels_prime, "attack", temperature)

    same_label = labels_prime[:, None] == labels_prime[None, :]
    A_cb = torch.where(same_label, wc_support, -wc_attack)
    A_cb.fill_diagonal_(0.0)
    return A_cb


def build_A_new(z_new, z_prime, alpha=100.0):
    exc_new = exceptionality_pairwise(z_new, z_prime, alpha=alpha)
    irrelevance = 1.0 - exc_new
    A_new = -irrelevance
    return torch.clamp(A_new, min=-1.0, max=0.0)


def run_argumentation_semantics(b_prime, b_new, A_cb, A_new, reasoning_steps=60):
    """
    b_prime: [N]
    b_new: [B]
    A_cb: [N, N]
    A_new: [B, N]
    returns S_final: [B, N]
    """
    B = b_new.size(0)
    S = b_prime.unsqueeze(0).repeat(B, 1)
    S = torch.relu(S + b_new.unsqueeze(1) * A_new)

    for _ in range(reasoning_steps):
        aggregation = S @ A_cb
        S = torch.relu(b_prime.unsqueeze(0) + aggregation)

    return S


def deep_arguing_forward(model, x, casebase_images, casebase_labels):
    """
    model must contain:
        encoder
        base_score_net
        edge_weight_net
        num_classes
        alpha
        reasoning_steps
        logsumexp_temperature
    """
    B = x.size(0)
    device = x.device

    # 1. Encode casebase and new images
    h_cb = model.encoder(casebase_images)  # [50, 64]
    h_new = model.encoder(x)               # [B, 64]

    # 2. Target arguments as mean embedding
    h_delta = h_cb.mean(dim=0, keepdim=True).repeat(model.num_classes, 1)  # [10, 64]
    labels_delta = torch.arange(model.num_classes, device=device, dtype=casebase_labels.dtype)

    # 3. A_prime = casebase + targets
    h_prime = torch.cat([h_cb, h_delta], dim=0)  # [60, 64]
    labels_prime = torch.cat([casebase_labels, labels_delta], dim=0)  # [60]

    # 4. Base scores
    b_prime = model.base_score_net(h_prime)  # [60]
    b_new = model.base_score_net(h_new)      # [B]

    # 5. Edge latents
    z_prime = model.edge_weight_net(h_prime)  # [60, 128]
    z_new = model.edge_weight_net(h_new)      # [B, 128]

    # 6. Build graphs
    A_cb = build_A_cb(
        z_prime=z_prime,
        labels_prime=labels_prime,
        alpha=model.alpha,
        temperature=model.logsumexp_temperature,
    )
    A_new = build_A_new(z_new=z_new, z_prime=z_prime, alpha=model.alpha)

    # 7. Semantics
    S_final = run_argumentation_semantics(
        b_prime=b_prime,
        b_new=b_new,
        A_cb=A_cb,
        A_new=A_new,
        reasoning_steps=model.reasoning_steps,
    )

    # 8. Target strengths as logits
    target_start = casebase_images.size(0)
    target_end = target_start + model.num_classes
    logits = S_final[:, target_start:target_end]

    return {
        "logits": logits,
        "A_cb": A_cb,
        "A_new": A_new,
        "b_prime": b_prime,
        "b_new": b_new,
        "S_final": S_final,
        "labels_prime": labels_prime,
        "target_indices": torch.arange(target_start, target_end, device=device),
        "debug": {
            "h_cb": h_cb,
            "h_delta": h_delta,
            "h_new": h_new,
            "z_prime": z_prime,
            "z_cb": z_prime[:target_start],
            "z_delta": z_prime[target_start:target_end],
            "z_new": z_new,
        },
    }
