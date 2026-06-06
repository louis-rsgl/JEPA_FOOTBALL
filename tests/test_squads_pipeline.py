from __future__ import annotations

from pathlib import Path

from worldcup_jepa.db.raw_payloads import register_raw_payload
from worldcup_jepa.db.session import Database
from worldcup_jepa.ingestion.api_football_client import RawResponseStore
from worldcup_jepa.normalization.persist_squads import (
    persist_all_registered_squads_payloads,
    persist_squads_payload,
)
from worldcup_jepa.state.build_world_state import build_world_state


def test_persist_squads_payload_creates_historical_membership_snapshots(
    tmp_path: Path,
) -> None:
    database = Database(tmp_path / "squads.sqlite3")
    database.initialize()
    first_payload = {
        "response": [
            {
                "team": {"id": 1, "name": "Canada", "national": True},
                "players": [
                    {"id": 101, "name": "Alpha One", "age": 25, "number": 9, "position": "Forward"},
                ],
            }
        ]
    }
    second_payload = {
        "response": [
            {
                "team": {"id": 1, "name": "Canada", "national": True},
                "players": [
                    {"id": 101, "name": "Alpha One", "age": 25, "number": 9, "position": "Forward"},
                    {"id": 102, "name": "Beta Two", "age": 22, "number": 18, "position": "Midfielder"},
                ],
            }
        ]
    }

    persist_squads_payload(
        database,
        first_payload,
        observed_at="2026-06-01T12:00:00+00:00",
        normalized_at="2026-06-01T12:05:00+00:00",
    )
    persist_squads_payload(
        database,
        second_payload,
        observed_at="2026-06-10T12:00:00+00:00",
        normalized_at="2026-06-10T12:05:00+00:00",
    )

    rows = database.fetch_all(
        "SELECT * FROM squad_memberships ORDER BY observed_at, player_id"
    )

    assert len(rows) == 3
    assert [row["player_id"] for row in rows] == ["101", "101", "102"]
    assert rows[0]["source_id"] != rows[1]["source_id"]


def test_registered_squads_payload_respects_temporal_cutoff_in_world_state(
    tmp_path: Path,
) -> None:
    database = Database(tmp_path / "squads-world.sqlite3")
    database.initialize()
    store = RawResponseStore(tmp_path / "raw")
    past_ref = store.store(
        resource="squads",
        query_key="team=1",
        fetched_at="2026-06-01T12:00:00+00:00",
        payload={
            "response": [
                {
                    "team": {"id": 1, "name": "Canada", "national": True},
                    "players": [
                        {"id": 101, "name": "Alpha One", "age": 25, "number": 9, "position": "Forward"},
                    ],
                }
            ]
        },
    )
    future_ref = store.store(
        resource="squads",
        query_key="team=1",
        fetched_at="2026-06-12T12:00:00+00:00",
        payload={
            "response": [
                {
                    "team": {"id": 1, "name": "Canada", "national": True},
                    "players": [
                        {"id": 101, "name": "Alpha One", "age": 25, "number": 9, "position": "Forward"},
                        {"id": 102, "name": "Beta Two", "age": 22, "number": 18, "position": "Midfielder"},
                    ],
                }
            ]
        },
    )
    register_raw_payload(database, past_ref)
    register_raw_payload(database, future_ref)
    persist_all_registered_squads_payloads(
        database,
        normalized_at="2026-06-12T12:05:00+00:00",
    )

    world_state = build_world_state(
        database,
        "2026-06-11T20:00:00+00:00",
        focus_team_ids=("1",),
    ).to_dict()

    assert [row["player_id"] for row in world_state["squad_memberships"]] == ["101"]
    assert world_state["summary"]["squad_membership_count"] == 1
    assert world_state["player_ids"] == ["101"]
