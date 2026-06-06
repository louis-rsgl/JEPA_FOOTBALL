from __future__ import annotations

from pathlib import Path

from worldcup_jepa.db.raw_payloads import register_raw_payload
from worldcup_jepa.db.session import Database
from worldcup_jepa.ingestion.api_football_client import RawResponseStore
from worldcup_jepa.normalization.persist_player_stats import (
    persist_all_registered_player_stats_payloads,
    persist_player_stats_payload,
)
from worldcup_jepa.state.build_outcome_state import build_outcome_state
from worldcup_jepa.state.build_world_state import build_world_state


def test_persist_player_stats_payload_upserts_rows(tmp_path: Path) -> None:
    database = Database(tmp_path / "player-stats.sqlite3")
    database.initialize()
    database.execute(
        """
        INSERT INTO matches (
            source_id, source_name, competition_id, season, kickoff_at, observed_at, status,
            stage, venue_id, home_team_id, away_team_id, home_score, away_score, is_neutral,
            created_at, updated_at, data_version
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            "123",
            "api-football",
            "10",
            "2026",
            "2026-06-11T20:00:00+00:00",
            "2026-06-11T22:00:00+00:00",
            "completed",
            "group",
            "90",
            "1",
            "2",
            2,
            1,
            0,
            "2026-06-11T22:00:00+00:00",
            "2026-06-11T22:00:00+00:00",
            1,
        ),
    )
    first_payload = {
        "response": [
            {
                "team": {"id": 1, "name": "Canada", "national": True},
                "players": [
                    {
                        "player": {"id": 101, "name": "Alpha One"},
                        "statistics": [
                            {
                                "games": {
                                    "minutes": 90,
                                    "number": 9,
                                    "position": "F",
                                    "rating": "7.1",
                                    "captain": True,
                                    "substitute": False,
                                },
                                "shots": {"total": 2, "on": 1},
                                "goals": {"total": 1, "assists": 0},
                                "passes": {"total": 20, "key": 2, "accuracy": 15},
                                "tackles": {"total": 1, "blocks": 0, "interceptions": 0},
                                "duels": {"total": 5, "won": 3},
                                "dribbles": {"attempts": 4, "success": 2},
                                "fouls": {"drawn": 1, "committed": 2},
                                "cards": {"yellow": 0, "red": 0},
                                "penalty": {"won": 0, "commited": 0, "scored": 0, "missed": 0, "saved": 0},
                            }
                        ],
                    }
                ],
            }
        ]
    }
    second_payload = {
        "response": [
            {
                "team": {"id": 1, "name": "Canada", "national": True},
                "players": [
                    {
                        "player": {"id": 101, "name": "Alpha One"},
                        "statistics": [
                            {
                                "games": {
                                    "minutes": 90,
                                    "number": 9,
                                    "position": "F",
                                    "rating": "7.5",
                                    "captain": True,
                                    "substitute": False,
                                },
                                "shots": {"total": 3, "on": 2},
                                "goals": {"total": 1, "assists": 1},
                                "passes": {"total": 25, "key": 3, "accuracy": 20},
                                "tackles": {"total": 2, "blocks": 0, "interceptions": 1},
                                "duels": {"total": 6, "won": 4},
                                "dribbles": {"attempts": 5, "success": 3},
                                "fouls": {"drawn": 1, "committed": 1},
                                "cards": {"yellow": 0, "red": 0},
                                "penalty": {"won": 0, "committed": 0, "scored": 0, "missed": 0, "saved": 0},
                            }
                        ],
                    }
                ],
            }
        ]
    }

    persist_player_stats_payload(
        database,
        "123",
        first_payload,
        observed_at="2026-06-11T21:00:00+00:00",
        normalized_at="2026-06-11T21:05:00+00:00",
    )
    created_at_before = database.fetch_one(
        "SELECT created_at FROM player_match_stats WHERE source_id = ?",
        ("123:1:101",),
    )["created_at"]

    persist_player_stats_payload(
        database,
        "123",
        second_payload,
        observed_at="2026-06-11T22:05:00+00:00",
        normalized_at="2026-06-11T22:10:00+00:00",
    )

    row = database.fetch_one(
        "SELECT * FROM player_match_stats WHERE source_id = ?",
        ("123:1:101",),
    )

    assert row["rating"] == 7.5
    assert row["shots_total"] == 3
    assert row["passes_total"] == 25
    assert row["assists"] == 1
    assert row["observed_at"] == "2026-06-11T22:05:00+00:00"
    assert row["created_at"] == created_at_before


def test_registered_player_stats_flow_into_world_and_outcome_state(
    tmp_path: Path,
) -> None:
    database = Database(tmp_path / "player-stats-world.sqlite3")
    database.initialize()
    database.executemany(
        """
        INSERT INTO matches (
            source_id, source_name, competition_id, season, kickoff_at, observed_at, status,
            stage, venue_id, home_team_id, away_team_id, home_score, away_score, is_neutral,
            created_at, updated_at, data_version
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        [
            (
                "m-past",
                "api-football",
                "10",
                "2026",
                "2026-06-01T20:00:00+00:00",
                "2026-06-01T22:00:00+00:00",
                "completed",
                "group",
                "90",
                "1",
                "2",
                1,
                0,
                0,
                "2026-06-01T22:00:00+00:00",
                "2026-06-01T22:00:00+00:00",
                1,
            ),
            (
                "m-target",
                "api-football",
                "10",
                "2026",
                "2026-06-11T20:00:00+00:00",
                "2026-06-11T22:00:00+00:00",
                "completed",
                "group",
                "91",
                "1",
                "3",
                2,
                1,
                0,
                "2026-06-11T22:00:00+00:00",
                "2026-06-11T22:00:00+00:00",
                1,
            ),
        ],
    )
    store = RawResponseStore(tmp_path / "raw")
    past_ref = store.store(
        resource="player_stats",
        query_key="fixture=m-past",
        fetched_at="2026-06-01T22:05:00+00:00",
        payload={
            "response": [
                {
                    "team": {"id": 1, "name": "Canada", "national": True},
                    "players": [
                        {
                            "player": {"id": 101, "name": "Alpha One"},
                            "statistics": [{"games": {"minutes": 90, "number": 9, "position": "F"}}],
                        }
                    ],
                }
            ]
        },
    )
    target_ref = store.store(
        resource="player_stats",
        query_key="fixture=m-target",
        fetched_at="2026-06-11T22:05:00+00:00",
        payload={
            "response": [
                {
                    "team": {"id": 1, "name": "Canada", "national": True},
                    "players": [
                        {
                            "player": {"id": 102, "name": "Beta Two"},
                            "statistics": [{"games": {"minutes": 90, "number": 10, "position": "M"}}],
                        }
                    ],
                }
            ]
        },
    )
    register_raw_payload(database, past_ref)
    register_raw_payload(database, target_ref)
    persist_all_registered_player_stats_payloads(
        database,
        normalized_at="2026-06-11T22:10:00+00:00",
    )

    world_state = build_world_state(
        database,
        "2026-06-11T20:00:00+00:00",
        focus_team_ids=("1", "3"),
    ).to_dict()
    match_row = database.fetch_one("SELECT * FROM matches WHERE source_id = ?", ("m-target",))
    outcome_state = build_outcome_state(database, match_row).to_dict()

    assert [row["match_id"] for row in world_state["player_match_stats"]] == ["m-past"]
    assert world_state["summary"]["player_match_stat_count"] == 1
    assert [row["match_id"] for row in outcome_state["player_match_stats"]] == ["m-target"]
