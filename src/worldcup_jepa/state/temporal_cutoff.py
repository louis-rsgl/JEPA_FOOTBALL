from __future__ import annotations

from typing import Any, Iterable, Mapping

from worldcup_jepa.utils import parse_datetime, row_to_dict, to_iso


class FutureDataLeakError(ValueError):
    """Raised when a record crosses the temporal cutoff."""


def is_available_before_cutoff(observed_at: str, cutoff_at: str) -> bool:
    return parse_datetime(observed_at) < parse_datetime(cutoff_at)


def ensure_strict_cutoff(
    observed_at: str,
    cutoff_at: str,
    *,
    label: str = "record",
) -> None:
    if is_available_before_cutoff(observed_at, cutoff_at):
        return
    raise FutureDataLeakError(
        f"{label} timestamp {to_iso(observed_at)} violates cutoff {to_iso(cutoff_at)}"
    )


def filter_records_before_cutoff(
    records: Iterable[Mapping[str, Any]],
    cutoff_at: str,
    *,
    observed_at_key: str = "observed_at",
) -> list[dict[str, Any]]:
    filtered: list[dict[str, Any]] = []
    for record in records:
        item = row_to_dict(record)
        ensure_strict_cutoff(
            item[observed_at_key],
            cutoff_at,
            label=f"{observed_at_key}:{item.get('source_id', 'unknown')}",
        )
        filtered.append(item)
    return filtered


def assert_no_future_records(
    records: Iterable[Mapping[str, Any]],
    cutoff_at: str,
    *,
    observed_at_key: str = "observed_at",
) -> None:
    for record in records:
        item = row_to_dict(record)
        ensure_strict_cutoff(
            item[observed_at_key],
            cutoff_at,
            label=f"{observed_at_key}:{item.get('source_id', 'unknown')}",
        )
