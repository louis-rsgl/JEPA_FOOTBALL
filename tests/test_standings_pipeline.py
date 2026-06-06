from __future__ import annotations

from pathlib import Path

from worldcup_jepa.db.raw_payloads import register_raw_payload
from worldcup_jepa.db.session import Database
from worldcup_jepa.ingestion.api_football_client import RawResponseStore
from worldcup_jepa.normalization.persist_standings import (
    persist_all_registered_standings_payloads,
    persist_standings_payload,
)
from worldcup_jepa.state.build_world_state import build_world_state


def test_persist_standings_payload_preserves_historical_snapshots(tmp_path: Path) -> None:
    database = Database(tmp_path / "standings.sqlite3")
    database.initialize()
    first_payload = {
        "response": [
            {
                "league": {
                    "id": 10,
                    "name": "FIFA World Cup",
                    "country": "World",
                    "season": 2026,
                    "standings": [
                        [
                            {
                                "rank": 2,
                                "team": {"id": 1, "name": "Canada", "national": True},
                                "points": 3,
                                "goalsDiff": 1,
                                "group": "Group A",
                                "form": "W",
                                "status": "same",
                                "description": "Promotion",
                                "all": {
                                    "played": 1,
                                    "win": 1,
                                    "draw": 0,
                                    "lose": 0,
                                    "goals": {"for": 2, "against": 1},
                                },
                            }
                        ]
                    ],
                }
            }
        ]
    }
    second_payload = {
        "response": [
            {
                "league": {
                    "id": 10,
                    "name": "FIFA World Cup",
                    "country": "World",
                    "season": 2026,
                    "standings": [
                        [
                            {
                                "rank": 1,
                                "team": {"id": 1, "name": "Canada", "national": True},
                                "points": 6,
                                "goalsDiff": 3,
                                "group": "Group A",
                                "form": "WW",
                                "status": "up",
                                "description": "Promotion",
                                "all": {
                                    "played": 2,
                                    "win": 2,
                                    "draw": 0,
                                    "lose": 0,
                                    "goals": {"for": 4, "against": 1},
                                },
                            }
                        ]
                    ],
                }
            }
        ]
    }

    persist_standings_payload(
        database,
        first_payload,
        observed_at="2026-06-12T00:00:00+00:00",
        normalized_at="2026-06-12T00:05:00+00:00",
    )
    persist_standings_payload(
        database,
        second_payload,
        observed_at="2026-06-16T00:00:00+00:00",
        normalized_at="2026-06-16T00:05:00+00:00",
    )

    rows = database.fetch_all(
        "SELECT * FROM standings ORDER BY observed_at",
    )

    assert database.fetch_one("SELECT COUNT(*) AS count FROM standings")["count"] == 2
    assert [row["points"] for row in rows] == [3, 6]
    assert [row["rank"] for row in rows] == [2, 1]
    assert rows[0]["source_id"] != rows[1]["source_id"]


def test_registered_standings_payload_is_available_in_world_state(
    tmp_path: Path,
) -> None:
    database = Database(tmp_path / "standings-world.sqlite3")
    database.initialize()
    store = RawResponseStore(tmp_path / "raw")
    past_ref = store.store(
        resource="standings",
        query_key="league=10&season=2026",
        fetched_at="2026-06-01T12:00:00+00:00",
        payload={
            "response": [
                {
                    "league": {
                        "id": 10,
                        "name": "FIFA World Cup",
                        "country": "World",
                        "season": 2026,
                        "standings": [
                            [
                                {
                                    "rank": 2,
                                    "team": {"id": 1, "name": "Canada", "national": True},
                                    "points": 3,
                                    "goalsDiff": 1,
                                    "group": "Group A",
                                    "form": "W",
                                    "status": "same",
                                    "description": "Promotion",
                                    "all": {
                                        "played": 1,
                                        "win": 1,
                                        "draw": 0,
                                        "lose": 0,
                                        "goals": {"for": 2, "against": 1},
                                    },
                                }
                            ]
                        ],
                    }
                }
            ]
        },
    )
    future_ref = store.store(
        resource="standings",
        query_key="league=10&season=2026",
        fetched_at="2026-06-15T12:00:00+00:00",
        payload={
            "response": [
                {
                    "league": {
                        "id": 10,
                        "name": "FIFA World Cup",
                        "country": "World",
                        "season": 2026,
                        "standings": [
                            [
                                {
                                    "rank": 1,
                                    "team": {"id": 1, "name": "Canada", "national": True},
                                    "points": 6,
                                    "goalsDiff": 3,
                                    "group": "Group A",
                                    "form": "WW",
                                    "status": "up",
                                    "description": "Promotion",
                                    "all": {
                                        "played": 2,
                                        "win": 2,
                                        "draw": 0,
                                        "lose": 0,
                                        "goals": {"for": 4, "against": 1},
                                    },
                                }
                            ]
                        ],
                    }
                }
            ]
        },
    )
    register_raw_payload(database, past_ref)
    register_raw_payload(database, future_ref)
    persist_all_registered_standings_payloads(
        database,
        normalized_at="2026-06-15T12:05:00+00:00",
    )

    world_state = build_world_state(
        database,
        "2026-06-11T20:00:00+00:00",
        focus_team_ids=("1",),
    ).to_dict()

    assert [row["points"] for row in world_state["standings"]] == [3]
    assert world_state["summary"]["standings_count"] == 1
