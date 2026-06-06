from __future__ import annotations

from collections import Counter
from typing import Iterable, Mapping

from worldcup_jepa.simulation.simulate_match import sample_outcome


def simulate_bracket(
    match_probabilities: Iterable[Mapping[str, float]],
    *,
    seed: int | None = None,
) -> list[str]:
    outcomes: list[str] = []
    offset = seed
    for probabilities in match_probabilities:
        outcomes.append(sample_outcome(probabilities, seed=offset))
        if offset is not None:
            offset += 1
    return outcomes


def outcome_frequencies(simulations: Iterable[Iterable[str]]) -> dict[str, int]:
    counter: Counter[str] = Counter()
    for simulation in simulations:
        counter.update(simulation)
    return dict(counter)
