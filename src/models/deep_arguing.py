from __future__ import annotations

import torch
import torch.nn as nn

from src.argumentation.graph_builder import build_A_cb, build_A_new
from src.argumentation.semantics import run_argumentation_semantics
from .cnn_encoder import MNISTCNNEncoder
from .heads import BaseScoreNet, EdgeWeightNet


class DeepArguingMNIST(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.num_classes = int(cfg.model.num_classes)
        self.alpha = float(cfg.argumentation.alpha)
        self.reasoning_steps = int(cfg.argumentation.reasoning_steps)
        self.logsumexp_temperature = float(cfg.argumentation.logsumexp_temperature)

        self.encoder = MNISTCNNEncoder(
            output_dim=cfg.model.feature_dim,
            in_channels=cfg.model.cnn_encoder.in_channels,
            conv_channels=cfg.model.cnn_encoder.conv_channels,
        )
        self.base_score_net = BaseScoreNet(
            input_dim=cfg.model.base_score_net.input_dim,
            hidden_dims=cfg.model.base_score_net.hidden_dims,
        )
        self.edge_weight_net = EdgeWeightNet(
            input_dim=cfg.model.edge_weight_net.input_dim,
            hidden_dims=cfg.model.edge_weight_net.hidden_dims,
            output_dim=cfg.model.edge_weight_net.output_dim,
        )

    def forward(self, x: torch.Tensor, casebase_images: torch.Tensor, casebase_labels: torch.Tensor):
        bsz = x.size(0)
        device = x.device

        h_cb = self.encoder(casebase_images)
        h_new = self.encoder(x)

        h_delta = h_cb.mean(dim=0, keepdim=True).repeat(self.num_classes, 1)
        labels_delta = torch.arange(self.num_classes, device=device, dtype=casebase_labels.dtype)

        h_prime = torch.cat([h_cb, h_delta], dim=0)
        labels_prime = torch.cat([casebase_labels, labels_delta], dim=0)

        b_prime = self.base_score_net(h_prime)
        b_new = self.base_score_net(h_new)

        z_prime = self.edge_weight_net(h_prime)
        z_new = self.edge_weight_net(h_new)

        A_cb = build_A_cb(z_prime, labels_prime, alpha=self.alpha, temperature=self.logsumexp_temperature)
        A_new = build_A_new(z_new, z_prime, alpha=self.alpha)

        S_final = run_argumentation_semantics(
            b_prime=b_prime,
            b_new=b_new,
            A_cb=A_cb,
            A_new=A_new,
            reasoning_steps=self.reasoning_steps,
        )

        t_start = casebase_images.size(0)
        t_end = t_start + self.num_classes
        logits = S_final[:, t_start:t_end]

        return {
            "logits": logits,
            "A_cb": A_cb,
            "A_new": A_new,
            "b_prime": b_prime,
            "b_new": b_new,
            "S_final": S_final,
            "labels_prime": labels_prime,
            "target_indices": torch.arange(t_start, t_end, device=device),
            "debug": {
                "h_cb": h_cb,
                "h_delta": h_delta,
                "h_new": h_new,
                "z_prime": z_prime,
                "z_cb": z_prime[:t_start],
                "z_delta": z_prime[t_start:t_end],
                "z_new": z_new,
            },
            "batch_size": bsz,
        }
