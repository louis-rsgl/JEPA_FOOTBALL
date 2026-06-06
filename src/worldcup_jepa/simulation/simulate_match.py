from __future__ import annotations

import random
from typing import Mapping


def normalize_probabilities(probabilities: Mapping[str, float]) -> dict[str, float]:
    total = sum(max(0.0, value) for value in probabilities.values())
    if total <= 0.0:
        raise ValueError("Probabilities must sum to a positive value")
    return {key: max(0.0, value) / total for key, value in probabilities.items()}


def most_likely_outcome(probabilities: Mapping[str, float]) -> str:
    normalized = normalize_probabilities(probabilities)
    return max(normalized, key=normalized.get)


def sample_outcome(probabilities: Mapping[str, float], *, seed: int | None = None) -> str:
    normalized = normalize_probabilities(probabilities)
    rng = random.Random(seed)
    outcomes = list(normalized.keys())
    weights = [normalized[outcome] for outcome in outcomes]
    return rng.choices(outcomes, weights=weights, k=1)[0]
