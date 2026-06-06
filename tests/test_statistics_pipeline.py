from __future__ import annotations

from pathlib import Path

from worldcup_jepa.db.raw_payloads import register_raw_payload
from worldcup_jepa.db.session import Database
from worldcup_jepa.ingestion.api_football_client import RawResponseStore
from worldcup_jepa.normalization.persist_statistics import (
    persist_all_registered_statistics_payloads,
    persist_statistics_payload,
)
from worldcup_jepa.state.build_outcome_state import build_outcome_state
from worldcup_jepa.state.build_world_state import build_world_state


def test_persist_statistics_payload_upserts_team_match_stats(tmp_path: Path) -> None:
    database = Database(tmp_path / "statistics.sqlite3")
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
                "statistics": [
                    {"type": "Shots on Goal", "value": 5},
                    {"type": "Ball Possession", "value": "47%"},
                ],
            }
        ]
    }
    second_payload = {
        "response": [
            {
                "team": {"id": 1, "name": "Canada", "national": True},
                "statistics": [
                    {"type": "Shots on Goal", "value": 6},
                    {"type": "Ball Possession", "value": "49%"},
                ],
            }
        ]
    }

    persist_statistics_payload(
        database,
        "123",
        first_payload,
        observed_at="2026-06-11T21:00:00+00:00",
        normalized_at="2026-06-11T21:05:00+00:00",
    )
    created_at_before = database.fetch_one(
        "SELECT created_at FROM team_match_stats WHERE source_id = ?",
        ("123:1:shots-on-goal",),
    )["created_at"]

    persist_statistics_payload(
        database,
        "123",
        second_payload,
        observed_at="2026-06-11T22:10:00+00:00",
        normalized_at="2026-06-11T22:15:00+00:00",
    )

    stat_row = database.fetch_one(
        "SELECT * FROM team_match_stats WHERE source_id = ?",
        ("123:1:shots-on-goal",),
    )
    possession_row = database.fetch_one(
        "SELECT * FROM team_match_stats WHERE source_id = ?",
        ("123:1:ball-possession",),
    )

    assert database.fetch_one("SELECT COUNT(*) AS count FROM team_match_stats")["count"] == 2
    assert stat_row["stat_value"] == "6"
    assert stat_row["stat_numeric_value"] == 6.0
    assert stat_row["observed_at"] == "2026-06-11T22:10:00+00:00"
    assert stat_row["created_at"] == created_at_before
    assert possession_row["stat_value"] == "49%"
    assert possession_row["stat_numeric_value"] == 49.0


def test_registered_statistics_payload_flows_into_world_and_outcome_state(
    tmp_path: Path,
) -> None:
    database = Database(tmp_path / "statistics-world.sqlite3")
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
        resource="statistics",
        query_key="fixture=m-past",
        fetched_at="2026-06-01T22:05:00+00:00",
        payload={
            "response": [
                {
                    "team": {"id": 1, "name": "Canada", "national": True},
                    "statistics": [{"type": "Shots on Goal", "value": 3}],
                }
            ]
        },
    )
    target_ref = store.store(
        resource="statistics",
        query_key="fixture=m-target",
        fetched_at="2026-06-11T22:05:00+00:00",
        payload={
            "response": [
                {
                    "team": {"id": 1, "name": "Canada", "national": True},
                    "statistics": [{"type": "Shots on Goal", "value": 7}],
                }
            ]
        },
    )
    register_raw_payload(database, past_ref)
    register_raw_payload(database, target_ref)
    persist_all_registered_statistics_payloads(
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

    assert [row["match_id"] for row in world_state["team_match_stats"]] == ["m-past"]
    assert world_state["summary"]["team_match_stat_count"] == 1
    assert [row["match_id"] for row in outcome_state["team_match_stats"]] == ["m-target"]
