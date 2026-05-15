from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import AdamW
from tqdm import tqdm

from src.data.casebase import build_casebase_kmeans
from src.data.mnist_datamodule import build_dataloaders, load_mnist_datasets
from src.models.baseline import BaselineCNN
from src.models.deep_arguing import DeepArguingMNIST
from src.training.evaluate import evaluate_deep_arguing
from src.training.metrics import compute_metrics
from src.training.trainer import train_deep_arguing
from src.utils.checkpoint import load_checkpoint, save_checkpoint
from src.utils.config import load_config
from src.utils.logging import write_json
from src.utils.seed import set_seed


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--mode", type=str, required=True, choices=["train", "test", "train_baseline", "aggregate"])
    p.add_argument("--checkpoint", type=str, default="")
    p.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2, 3, 4])
    return p.parse_args()


def _device(cfg):
    return torch.device("cuda" if cfg.project.device == "cuda" and torch.cuda.is_available() else "cpu")


def train_baseline(cfg, train_loader, val_loader, test_loader, seed, device):
    model = BaselineCNN(num_classes=cfg.model.num_classes, feature_dim=cfg.model.feature_dim).to(device)
    opt = AdamW(model.parameters(), lr=cfg.baseline.lr, weight_decay=cfg.baseline.weight_decay)

    for _ in range(cfg.baseline.epochs):
        model.train()
        for x, y in tqdm(train_loader, desc="baseline", leave=False):
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = F.cross_entropy(logits, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.baseline.grad_clip_max_norm)
            opt.step()

    model.eval()
    preds, labels = [], []
    with torch.no_grad():
        for x, y in test_loader:
            logits = model(x.to(device))
            preds.append(logits.argmax(1).cpu())
            labels.append(y)
    metrics = compute_metrics(torch.cat(labels).numpy(), torch.cat(preds).numpy())

    out = Path(cfg.project.output_dir)
    save_checkpoint(out / "checkpoints" / f"baseline_seed{seed}.pt", {"model": model.state_dict(), "seed": seed})
    write_json(out / "logs" / f"baseline_test_seed{seed}.json", metrics)


def build_casebase(cfg, train_dataset, device):
    # Per spec default: use pretrained encoder when building casebase.
    pre_encoder = BaselineCNN(num_classes=cfg.model.num_classes, feature_dim=cfg.model.feature_dim).encoder.to(device)
    return build_casebase_kmeans(
        encoder=pre_encoder,
        dataset=train_dataset,
        num_classes=cfg.model.num_classes,
        clusters_per_class=cfg.casebase.clusters_per_class,
        batch_size=cfg.casebase.build_with.batch_size,
        device=device,
    )


def run_train(cfg, seed):
    set_seed(seed)
    device = _device(cfg)

    train_set, val_set, test_set = load_mnist_datasets(cfg, seed)
    train_loader, val_loader, _ = build_dataloaders(cfg, train_set, val_set, test_set)

    casebase = build_casebase(cfg, train_set, device)
    casebase_images = casebase["images"].to(device)
    casebase_labels = casebase["labels"].to(device)

    model = DeepArguingMNIST(cfg).to(device)
    train_deep_arguing(model, train_loader, val_loader, casebase_images, casebase_labels, cfg, device, seed)


def run_test(cfg, seed, checkpoint_path):
    set_seed(seed)
    device = _device(cfg)

    train_set, val_set, test_set = load_mnist_datasets(cfg, seed)
    _, _, test_loader = build_dataloaders(cfg, train_set, val_set, test_set)

    casebase = build_casebase(cfg, train_set, device)
    casebase_images = casebase["images"].to(device)
    casebase_labels = casebase["labels"].to(device)

    model = DeepArguingMNIST(cfg).to(device)
    ckpt = load_checkpoint(checkpoint_path, map_location=str(device))
    model.load_state_dict(ckpt["model"])

    metrics = evaluate_deep_arguing(model, test_loader, casebase_images, casebase_labels, device)
    out = Path(cfg.project.output_dir)
    write_json(out / "logs" / f"test_seed{seed}.json", metrics)


def run_aggregate(cfg, seeds):
    out = Path(cfg.project.output_dir)
    vals = []
    for s in seeds:
        p = out / "logs" / f"test_seed{s}.json"
        if p.exists():
            import json

            vals.append(json.loads(p.read_text(encoding="utf-8"))["macro_f1"])
    if not vals:
        raise RuntimeError("No test_seed*.json files found for aggregation")

    summary = {
        "seeds": seeds,
        "macro_f1_mean": float(np.mean(vals)),
        "macro_f1_std": float(np.std(vals)),
        "macro_f1_values": vals,
    }
    write_json(out / "logs" / "aggregate.json", summary)


def main():
    args = parse_args()
    cfg = load_config(args.config)

    if args.mode == "train":
        run_train(cfg, args.seed)
    elif args.mode == "test":
        if not args.checkpoint:
            raise ValueError("--checkpoint is required in test mode")
        run_test(cfg, args.seed, args.checkpoint)
    elif args.mode == "train_baseline":
        set_seed(args.seed)
        device = _device(cfg)
        train_set, val_set, test_set = load_mnist_datasets(cfg, args.seed)
        train_loader, val_loader, test_loader = build_dataloaders(cfg, train_set, val_set, test_set)
        train_baseline(cfg, train_loader, val_loader, test_loader, args.seed, device)
    elif args.mode == "aggregate":
        run_aggregate(cfg, args.seeds)


if __name__ == "__main__":
    main()
