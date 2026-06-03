"""Shared kNN-OOD scorer utilities.

The project uses the k-th nearest-neighbor distance in normalized feature
space, matching the KNN-OOD scoring rule. Distances are returned as squared
L2 distances because normalized-feature matrix multiplication computes them
directly and this is monotone-equivalent to Euclidean distance for all ranking
and tail-threshold uses in this project.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class KNNFeatureIndex:
    reference: np.ndarray
    k: int
    device: str = "cuda"
    batch_size: int = 4096


def normalize_features_np(features: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    features = features.astype(np.float32, copy=False)
    norms = np.linalg.norm(features, axis=1, keepdims=True)
    return features / np.maximum(norms, eps)


def make_knn_index(
    reference_features: np.ndarray,
    *,
    k: int,
    device: str = "cuda",
    batch_size: int = 4096,
) -> KNNFeatureIndex:
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}")
    reference = np.ascontiguousarray(normalize_features_np(reference_features))
    return KNNFeatureIndex(reference=reference, k=min(k, len(reference)), device=device, batch_size=batch_size)


def kth_neighbor_distance(
    index: KNNFeatureIndex,
    query_features: np.ndarray,
    *,
    exclude_self: bool = False,
) -> np.ndarray:
    query = np.ascontiguousarray(normalize_features_np(query_features))
    if exclude_self and len(query) != len(index.reference):
        raise ValueError("exclude_self=True requires query and reference to have the same row count and order")
    device = torch.device(index.device if index.device == "cuda" and torch.cuda.is_available() else "cpu")
    reference = torch.from_numpy(index.reference).to(device=device, dtype=torch.float32)
    k = min(index.k, len(index.reference) - (1 if exclude_self else 0))
    if k <= 0:
        raise ValueError("k must leave at least one neighbor after self-exclusion")
    out: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(query), index.batch_size):
            stop = min(start + index.batch_size, len(query))
            chunk = torch.from_numpy(query[start:stop]).to(device=device, dtype=torch.float32)
            sim = chunk @ reference.T
            distances = (2.0 - 2.0 * sim).clamp_min_(0.0)
            if exclude_self:
                rows = torch.arange(stop - start, device=device)
                cols = torch.arange(start, stop, device=device)
                distances[rows, cols] = float("inf")
            kth = torch.topk(distances, k=k, dim=1, largest=False).values[:, -1]
            out.append(kth.cpu().numpy().astype(np.float32, copy=False))
    return np.concatenate(out, axis=0)
