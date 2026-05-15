from __future__ import annotations

import json
from pathlib import Path

import torch


def export_explanation_graph(A_cb: torch.Tensor, A_new: torch.Tensor, labels_prime: torch.Tensor, output_path: str | Path) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    a_cb = A_cb.detach().cpu()
    a_new = A_new.detach().cpu()
    labels = labels_prime.detach().cpu().tolist()

    edges = []
    n = a_cb.size(0)
    for i in range(n):
        for j in range(n):
            w = float(a_cb[i, j])
            if i != j and abs(w) > 0:
                edges.append({"src": i, "dst": j, "weight": w, "type": "support" if w > 0 else "attack"})

    for b in range(a_new.size(0)):
        for j in range(a_new.size(1)):
            w = float(a_new[b, j])
            if abs(w) > 0:
                edges.append({"src": f"new_{b}", "dst": j, "weight": w, "type": "irrelevance"})

    payload = {"nodes": [{"id": i, "label": int(labels[i])} for i in range(len(labels))], "edges": edges}
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
