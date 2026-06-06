from __future__ import annotations

import math
from typing import Mapping, Sequence


def embedding_norms(embeddings: Sequence[Sequence[float]]) -> list[float]:
    return [math.sqrt(sum(value * value for value in embedding)) for embedding in embeddings]


def dataset_summary(world_state: Mapping[str, object]) -> dict[str, int]:
    summary = world_state.get("summary", {})
    if isinstance(summary, dict):
        return {str(key): int(value) for key, value in summary.items()}
    raise TypeError("world_state.summary must be a dictionary")
