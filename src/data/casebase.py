from __future__ import annotations

from typing import List, Tuple

import numpy as np
import torch
from sklearn.cluster import KMeans
from torch.utils.data import DataLoader


def extract_features(encoder, dataset, batch_size: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    encoder.eval()
    feats: List[torch.Tensor] = []
    imgs: List[torch.Tensor] = []
    labels: List[torch.Tensor] = []

    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            h = encoder(x)
            feats.append(h.cpu())
            imgs.append(x.cpu())
            labels.append(y.cpu())

    return torch.cat(feats), torch.cat(imgs), torch.cat(labels)


def build_casebase_kmeans(encoder, dataset, num_classes: int, clusters_per_class: int, batch_size: int, device: torch.device):
    features, images, labels = extract_features(encoder, dataset, batch_size=batch_size, device=device)

    case_imgs: List[torch.Tensor] = []
    case_labels: List[torch.Tensor] = []
    case_indices: List[int] = []

    for c in range(num_classes):
        cls_idx = torch.where(labels == c)[0]
        cls_feat = features[cls_idx].numpy()

        kmeans = KMeans(n_clusters=clusters_per_class, random_state=0, n_init=10)
        kmeans.fit(cls_feat)

        centroids = kmeans.cluster_centers_
        for k in range(clusters_per_class):
            members = np.where(kmeans.labels_ == k)[0]
            if len(members) == 0:
                continue
            member_feat = cls_feat[members]
            d2 = ((member_feat - centroids[k]) ** 2).sum(axis=1)
            chosen_local = int(members[np.argmin(d2)])
            chosen_global = int(cls_idx[chosen_local].item())
            case_indices.append(chosen_global)
            case_imgs.append(images[chosen_global])
            case_labels.append(labels[chosen_global])

    return {
        "images": torch.stack(case_imgs, dim=0),
        "labels": torch.stack(case_labels, dim=0).long(),
        "indices": case_indices,
    }
