from __future__ import annotations

from pathlib import Path

from worldcup_jepa.db.raw_payloads import register_raw_payload
from worldcup_jepa.db.session import Database
from worldcup_jepa.ingestion.api_football_client import RawResponseStore
from worldcup_jepa.normalization.persist_injuries import (
    persist_all_registered_injuries_payloads,
    persist_injuries_payload,
)
from worldcup_jepa.state.build_world_state import build_world_state


def test_persist_injuries_payload_creates_historical_availability_records(
    tmp_path: Path,
) -> None:
    database = Database(tmp_path / "injuries.sqlite3")
    database.initialize()
    first_payload = {
        "response": [
            {
                "player": {
                    "id": 101,
                    "name": "Alpha One",
                    "type": "Injury",
                    "reason": "Hamstring",
                },
                "team": {"id": 1, "name": "Canada", "national": True},
                "fixture": {"id": 123, "date": "2026-06-11T20:00:00+00:00"},
                "league": {"id": 10, "season": 2026},
            }
        ]
    }
    second_payload = {
        "response": [
            {
                "player": {
                    "id": 101,
                    "name": "Alpha One",
                    "type": "Suspension",
                    "reason": "Red Card",
                },
                "team": {"id": 1, "name": "Canada", "national": True},
                "fixture": {"id": 124, "date": "2026-06-15T20:00:00+00:00"},
                "league": {"id": 10, "season": 2026},
            }
        ]
    }

    persist_injuries_payload(
        database,
        first_payload,
        observed_at="2026-06-10T12:00:00+00:00",
        normalized_at="2026-06-10T12:05:00+00:00",
    )
    persist_injuries_payload(
        database,
        second_payload,
        observed_at="2026-06-14T12:00:00+00:00",
        normalized_at="2026-06-14T12:05:00+00:00",
    )

    rows = database.fetch_all(
        "SELECT * FROM availability_records ORDER BY observed_at, source_id"
    )

    assert len(rows) == 2
    assert [row["status"] for row in rows] == ["injury", "suspension"]
    assert rows[0]["player_id"] == "101"
    assert rows[1]["team_id"] == "1"


def test_registered_injuries_payload_respects_temporal_cutoff_in_world_state(
    tmp_path: Path,
) -> None:
    database = Database(tmp_path / "injuries-world.sqlite3")
    database.initialize()
    store = RawResponseStore(tmp_path / "raw")
    past_ref = store.store(
        resource="injuries",
        query_key="fixture=123",
        fetched_at="2026-06-10T12:00:00+00:00",
        payload={
            "response": [
                {
                    "player": {
                        "id": 101,
                        "name": "Alpha One",
                        "type": "Injury",
                        "reason": "Hamstring",
                    },
                    "team": {"id": 1, "name": "Canada", "national": True},
                    "fixture": {"id": 123, "date": "2026-06-11T20:00:00+00:00"},
                    "league": {"id": 10, "season": 2026},
                }
            ]
        },
    )
    future_ref = store.store(
        resource="injuries",
        query_key="fixture=124",
        fetched_at="2026-06-14T12:00:00+00:00",
        payload={
            "response": [
                {
                    "player": {
                        "id": 102,
                        "name": "Beta Two",
                        "type": "Suspension",
                        "reason": "Red Card",
                    },
                    "team": {"id": 1, "name": "Canada", "national": True},
                    "fixture": {"id": 124, "date": "2026-06-15T20:00:00+00:00"},
                    "league": {"id": 10, "season": 2026},
                }
            ]
        },
    )
    register_raw_payload(database, past_ref)
    register_raw_payload(database, future_ref)
    persist_all_registered_injuries_payloads(
        database,
        normalized_at="2026-06-14T12:05:00+00:00",
    )

    world_state = build_world_state(
        database,
        "2026-06-11T20:00:00+00:00",
        focus_team_ids=("1",),
    ).to_dict()

    assert [row["player_id"] for row in world_state["availability_records"]] == ["101"]
    assert world_state["summary"]["availability_count"] == 1
    assert world_state["player_ids"] == ["101"]
