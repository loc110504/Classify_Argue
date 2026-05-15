"""
Pseudo-code for Deep Arguing MNIST training loop.
"""

import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix


def dag_loss(A):
    n = A.size(0)
    return torch.trace(torch.matrix_exp(A * A)) - n


def sparsity_loss(A):
    n = A.size(-1)
    return A.abs().sum() / n


def target_exceptionality_loss(z_cb, z_delta, exceptionality_pairwise, alpha=100.0):
    exc_cb_delta = exceptionality_pairwise(z_cb, z_delta, alpha=alpha)
    exc_delta_cb = exceptionality_pairwise(z_delta, z_cb, alpha=alpha)
    return F.mse_loss(exc_cb_delta, torch.ones_like(exc_cb_delta)) + \
        F.mse_loss(exc_delta_cb, torch.zeros_like(exc_delta_cb))


def compute_full_loss(outputs, y, exceptionality_pairwise, cfg):
    logits = outputs["logits"]
    A_cb = outputs["A_cb"]
    A_new = outputs["A_new"]
    z_cb = outputs["debug"]["z_cb"]
    z_delta = outputs["debug"]["z_delta"]

    L_task = F.cross_entropy(logits, y)
    L_delta = target_exceptionality_loss(
        z_cb=z_cb,
        z_delta=z_delta,
        exceptionality_pairwise=exceptionality_pairwise,
        alpha=cfg.argumentation.alpha,
    )
    L_dag = dag_loss(A_cb)
    L_sp_cb = sparsity_loss(A_cb)
    L_sp_new = sparsity_loss(A_new)

    loss = (
        L_task
        + cfg.loss.lambda_delta * L_delta
        + cfg.loss.lambda_dag * L_dag
        + cfg.loss.lambda_sparse_cb * L_sp_cb
        + cfg.loss.lambda_sparse_new * L_sp_new
    )

    return loss, {
        "loss_task": float(L_task.detach().cpu()),
        "loss_delta": float(L_delta.detach().cpu()),
        "loss_dag": float(L_dag.detach().cpu()),
        "loss_sparse_cb": float(L_sp_cb.detach().cpu()),
        "loss_sparse_new": float(L_sp_new.detach().cpu()),
    }


def train_one_epoch(model, train_loader, optimizer, casebase_images, casebase_labels, cfg, device):
    model.train()
    running_loss = 0.0

    casebase_images = casebase_images.to(device)
    casebase_labels = casebase_labels.to(device)

    for step, (x, y) in enumerate(train_loader):
        x = x.to(device)
        y = y.to(device)

        outputs = model(x, casebase_images, casebase_labels)
        loss, loss_parts = compute_full_loss(outputs, y, model.exceptionality_pairwise, cfg)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.training.grad_clip_max_norm)
        optimizer.step()

        running_loss += float(loss.detach().cpu())

    return running_loss / max(len(train_loader), 1)


@torch.no_grad()
def evaluate(model, loader, casebase_images, casebase_labels, device):
    model.eval()
    casebase_images = casebase_images.to(device)
    casebase_labels = casebase_labels.to(device)

    preds_all = []
    labels_all = []

    for x, y in loader:
        x = x.to(device)
        y = y.to(device)
        outputs = model(x, casebase_images, casebase_labels)
        logits = outputs["logits"]
        preds = logits.argmax(dim=1)
        preds_all.append(preds.cpu())
        labels_all.append(y.cpu())

    y_pred = torch.cat(preds_all).numpy()
    y_true = torch.cat(labels_all).numpy()

    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
        "per_class_f1": f1_score(y_true, y_pred, average=None).tolist(),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }
