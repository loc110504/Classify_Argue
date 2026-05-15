from __future__ import annotations

import torch

from .metrics import compute_metrics


@torch.no_grad()
def evaluate_deep_arguing(model, loader, casebase_images, casebase_labels, device):
    model.eval()
    casebase_images = casebase_images.to(device)
    casebase_labels = casebase_labels.to(device)

    preds_all = []
    labels_all = []

    for x, y in loader:
        x = x.to(device)
        y = y.to(device)
        outputs = model(x, casebase_images, casebase_labels)
        preds_all.append(outputs["logits"].argmax(dim=1).cpu())
        labels_all.append(y.cpu())

    y_pred = torch.cat(preds_all).numpy()
    y_true = torch.cat(labels_all).numpy()
    return compute_metrics(y_true, y_pred)
