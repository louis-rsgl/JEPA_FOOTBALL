from __future__ import annotations

from typing import Mapping, Sequence


def brier_score(probabilities: Mapping[str, float], actual: str) -> float:
    labels = set(probabilities) | {actual}
    return sum(
        (probabilities.get(label, 0.0) - (1.0 if label == actual else 0.0)) ** 2
        for label in labels
    ) / len(labels)


def mean_brier_score(rows: Sequence[tuple[Mapping[str, float], str]]) -> float:
    if not rows:
        return 0.0
    return sum(brier_score(probabilities, actual) for probabilities, actual in rows) / len(
        rows
    )


def calibration_bins(
    rows: Sequence[tuple[Mapping[str, float], str]],
    *,
    num_bins: int = 10,
) -> list[dict[str, float]]:
    if num_bins <= 0:
        raise ValueError("num_bins must be positive")

    bins = [
        {
            "lower_bound": index / num_bins,
            "upper_bound": (index + 1) / num_bins,
            "sample_count": 0.0,
            "confidence_sum": 0.0,
            "accuracy_sum": 0.0,
        }
        for index in range(num_bins)
    ]
    for probabilities, actual in rows:
        predicted_label, confidence = max(
            probabilities.items(),
            key=lambda item: item[1],
        )
        bin_index = min(int(confidence * num_bins), num_bins - 1)
        bucket = bins[bin_index]
        bucket["sample_count"] += 1.0
        bucket["confidence_sum"] += confidence
        bucket["accuracy_sum"] += float(predicted_label == actual)

    result: list[dict[str, float]] = []
    for bucket in bins:
        sample_count = bucket["sample_count"]
        result.append(
            {
                "lower_bound": bucket["lower_bound"],
                "upper_bound": bucket["upper_bound"],
                "sample_count": sample_count,
                "confidence": (
                    bucket["confidence_sum"] / sample_count if sample_count else 0.0
                ),
                "accuracy": (
                    bucket["accuracy_sum"] / sample_count if sample_count else 0.0
                ),
            }
        )
    return result


def expected_calibration_error(
    rows: Sequence[tuple[Mapping[str, float], str]],
    *,
    num_bins: int = 10,
) -> float:
    if not rows:
        return 0.0
    bins = calibration_bins(rows, num_bins=num_bins)
    total = float(len(rows))
    return sum(
        (bucket["sample_count"] / total)
        * abs(bucket["accuracy"] - bucket["confidence"])
        for bucket in bins
    )
