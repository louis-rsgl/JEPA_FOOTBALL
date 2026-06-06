from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn.functional as F


def l2_loss(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right):
        raise ValueError("Embeddings must have the same length")
    if not left:
        return 0.0
    return sum((a - b) ** 2 for a, b in zip(left, right)) / len(left)


def cosine_distance(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right):
        raise ValueError("Embeddings must have the same length")
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if left_norm == 0.0 or right_norm == 0.0:
        return 1.0
    dot = sum(a * b for a, b in zip(left, right))
    return 1.0 - (dot / (left_norm * right_norm))


def variance_regularization(embeddings: Sequence[Sequence[float]]) -> float:
    if not embeddings:
        return 0.0
    dimensions = len(embeddings[0])
    if dimensions == 0:
        return 0.0
    penalty = 0.0
    for index in range(dimensions):
        values = [embedding[index] for embedding in embeddings]
        mean = sum(values) / len(values)
        variance = sum((value - mean) ** 2 for value in values) / len(values)
        penalty += max(0.0, 1.0 - variance)
    return penalty / dimensions


def collapse_penalty(embeddings: Sequence[Sequence[float]]) -> float:
    if len(embeddings) < 2:
        return 0.0
    anchor = embeddings[0]
    return sum(cosine_distance(anchor, embedding) == 0.0 for embedding in embeddings[1:]) / (
        len(embeddings) - 1
    )


def tensor_l2_loss(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    if left.shape != right.shape:
        raise ValueError("Embeddings must have the same shape")
    return F.mse_loss(left, right)


def tensor_cosine_loss(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    if left.shape != right.shape:
        raise ValueError("Embeddings must have the same shape")
    similarity = F.cosine_similarity(left, right, dim=-1)
    return (1.0 - similarity).mean()


def tensor_variance_regularization(embeddings: torch.Tensor) -> torch.Tensor:
    if embeddings.ndim != 2:
        raise ValueError("Expected a [batch, latent_dim] tensor")
    std = torch.sqrt(embeddings.var(dim=0, unbiased=False) + 1e-4)
    return torch.relu(1.0 - std).mean()


def jepa_latent_losses(
    predicted: torch.Tensor,
    target: torch.Tensor,
    *,
    cosine_weight: float = 1.0,
    variance_weight: float = 0.1,
) -> dict[str, torch.Tensor]:
    l2 = tensor_l2_loss(predicted, target)
    cosine = tensor_cosine_loss(predicted, target)
    variance = tensor_variance_regularization(predicted)
    total = l2 + (cosine_weight * cosine) + (variance_weight * variance)
    return {
        "total": total,
        "l2": l2,
        "cosine": cosine,
        "variance": variance,
    }
