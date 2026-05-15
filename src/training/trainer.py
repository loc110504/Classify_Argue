from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import AdamW
from tqdm import tqdm

from src.argumentation.losses import dag_loss, sparsity_loss, target_exceptionality_loss
from src.training.evaluate import evaluate_deep_arguing
from src.utils.checkpoint import save_checkpoint
from src.utils.logging import append_jsonl


def compute_full_loss(outputs, y, cfg):
    logits = outputs["logits"]
    A_cb = outputs["A_cb"]
    A_new = outputs["A_new"]
    z_cb = outputs["debug"]["z_cb"]
    z_delta = outputs["debug"]["z_delta"]

    l_task = F.cross_entropy(logits, y)
    l_delta = target_exceptionality_loss(z_cb, z_delta, alpha=cfg.argumentation.alpha)
    l_dag = dag_loss(A_cb)
    l_sp_cb = sparsity_loss(A_cb)
    l_sp_new = sparsity_loss(A_new)

    loss = (
        l_task
        + cfg.loss.lambda_delta * l_delta
        + cfg.loss.lambda_dag * l_dag
        + cfg.loss.lambda_sparse_cb * l_sp_cb
        + cfg.loss.lambda_sparse_new * l_sp_new
    )

    return loss, {
        "loss_task": float(l_task.detach().cpu()),
        "loss_delta": float(l_delta.detach().cpu()),
        "loss_dag": float(l_dag.detach().cpu()),
        "loss_sparse_cb": float(l_sp_cb.detach().cpu()),
        "loss_sparse_new": float(l_sp_new.detach().cpu()),
    }


def train_one_epoch(model, train_loader, optimizer, casebase_images, casebase_labels, cfg, device):
    model.train()
    running = 0.0
    casebase_images = casebase_images.to(device)
    casebase_labels = casebase_labels.to(device)

    for x, y in tqdm(train_loader, desc="train", leave=False):
        x = x.to(device)
        y = y.to(device)

        outputs = model(x, casebase_images, casebase_labels)
        loss, _ = compute_full_loss(outputs, y, cfg)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.training.grad_clip_max_norm)
        optimizer.step()

        running += float(loss.detach().cpu())

    return running / max(1, len(train_loader))


def train_deep_arguing(model, train_loader, val_loader, casebase_images, casebase_labels, cfg, device, seed):
    optimizer = AdamW(model.parameters(), lr=cfg.training.lr, weight_decay=cfg.training.weight_decay)
    out_dir = Path(cfg.project.output_dir)
    logs_path = out_dir / "logs" / f"train_seed{seed}.jsonl"
    ckpt_best = out_dir / "checkpoints" / f"best_seed{seed}.pt"
    ckpt_last = out_dir / "checkpoints" / f"last_seed{seed}.pt"

    best = -np.inf
    for epoch in range(cfg.training.epochs):
        train_loss = train_one_epoch(model, train_loader, optimizer, casebase_images, casebase_labels, cfg, device)
        val_metrics = evaluate_deep_arguing(model, val_loader, casebase_images, casebase_labels, device)

        row = {"epoch": epoch, "train_loss": train_loss, **val_metrics}
        append_jsonl(logs_path, row)

        metric = val_metrics["macro_f1"]
        payload = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "epoch": epoch,
            "val_metrics": val_metrics,
            "seed": seed,
        }
        save_checkpoint(ckpt_last, payload)
        if metric > best:
            best = metric
            save_checkpoint(ckpt_best, payload)
