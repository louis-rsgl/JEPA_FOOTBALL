from __future__ import annotations

import pytest

from worldcup_jepa.state.temporal_cutoff import (
    FutureDataLeakError,
    ensure_strict_cutoff,
    is_available_before_cutoff,
)


def test_is_available_before_cutoff_requires_strict_precedence() -> None:
    cutoff = "2026-06-11T20:00:00+00:00"

    assert is_available_before_cutoff("2026-06-11T19:59:59+00:00", cutoff)
    assert not is_available_before_cutoff("2026-06-11T20:00:00+00:00", cutoff)
    assert not is_available_before_cutoff("2026-06-11T20:00:01+00:00", cutoff)


def test_ensure_strict_cutoff_raises_for_future_data() -> None:
    with pytest.raises(FutureDataLeakError):
        ensure_strict_cutoff(
            "2026-06-11T20:00:00+00:00",
            "2026-06-11T20:00:00+00:00",
            label="lineup",
        )
