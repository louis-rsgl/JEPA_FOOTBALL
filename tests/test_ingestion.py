from __future__ import annotations

from worldcup_jepa.normalization.normalize_fixtures import normalize_fixture_payload


def test_normalize_fixture_payload_extracts_core_fields() -> None:
    payload = {
        "response": [
            {
                "fixture": {
                    "id": 123,
                    "date": "2025-09-01T18:00:00+00:00",
                    "status": {"short": "FT"},
                    "venue": {"id": 777},
                },
                "league": {
                    "id": 88,
                    "season": 2025,
                    "round": "Group Stage - 1",
                },
                "teams": {
                    "home": {"id": 1},
                    "away": {"id": 2},
                },
                "goals": {"home": 2, "away": 0},
            }
        ]
    }

    rows = normalize_fixture_payload(
        payload,
        observed_at="2025-09-01T20:00:00+00:00",
    )

    assert len(rows) == 1
    assert rows[0]["source_id"] == "123"
    assert rows[0]["competition_id"] == "88"
    assert rows[0]["status"] == "completed"
    assert rows[0]["home_team_id"] == "1"
    assert rows[0]["away_team_id"] == "2"
    assert rows[0]["home_score"] == 2
