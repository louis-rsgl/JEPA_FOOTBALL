from __future__ import annotations

from pathlib import Path

from worldcup_jepa.db.raw_payloads import register_raw_payload
from worldcup_jepa.db.session import Database
from worldcup_jepa.ingestion.api_football_client import RawResponseStore
from worldcup_jepa.normalization.persist_lineups import (
    persist_all_registered_lineups_payloads,
    persist_lineups_payload,
)
from worldcup_jepa.normalization.persist_players import (
    persist_all_registered_players_payloads,
    persist_players_payload,
)


def test_persist_players_payload_upserts_players_and_teams(tmp_path: Path) -> None:
    database = Database(tmp_path / "players.sqlite3")
    database.initialize()
    first_payload = {
        "response": [
            {
                "player": {
                    "id": 101,
                    "name": "Alpha One",
                    "firstname": "Alpha",
                    "lastname": "One",
                    "nationality": "Canada",
                    "birth": {"date": "2000-01-01"},
                },
                "statistics": [{"team": {"id": 1, "name": "Canada", "national": True}}],
            }
        ]
    }
    second_payload = {
        "response": [
            {
                "player": {
                    "id": 101,
                    "name": "Alpha Prime",
                    "firstname": "Alpha",
                    "lastname": "Prime",
                    "nationality": "Canada",
                    "birth": {"date": "2000-01-01"},
                },
                "statistics": [{"team": {"id": 1, "name": "Canada", "national": True}}],
            },
            {
                "player": {
                    "id": 102,
                    "name": "Beta Two",
                    "firstname": "Beta",
                    "lastname": "Two",
                    "nationality": "Canada",
                    "birth": {"date": "2001-02-02"},
                },
                "statistics": [{"team": {"id": 1, "name": "Canada", "national": True}}],
            },
        ]
    }

    persist_players_payload(
        database,
        first_payload,
        normalized_at="2026-06-01T12:00:00+00:00",
    )
    created_at_before = database.fetch_one(
        "SELECT created_at FROM players WHERE source_id = ?",
        ("101",),
    )["created_at"]

    persist_players_payload(
        database,
        second_payload,
        normalized_at="2026-06-02T12:00:00+00:00",
    )

    counts = {
        "players": database.fetch_one("SELECT COUNT(*) AS count FROM players")["count"],
        "teams": database.fetch_one("SELECT COUNT(*) AS count FROM teams")["count"],
    }
    player_row = database.fetch_one("SELECT * FROM players WHERE source_id = ?", ("101",))

    assert counts == {"players": 2, "teams": 1}
    assert player_row["name"] == "Alpha Prime"
    assert player_row["last_name"] == "Prime"
    assert player_row["created_at"] == created_at_before


def test_persist_all_registered_players_payloads_reads_registry(tmp_path: Path) -> None:
    database = Database(tmp_path / "players-registry.sqlite3")
    database.initialize()
    store = RawResponseStore(tmp_path / "raw")
    payload = {
        "response": [
            {
                "player": {
                    "id": 201,
                    "name": "Gamma Three",
                    "firstname": "Gamma",
                    "lastname": "Three",
                    "nationality": "USA",
                    "birth": {"date": "1999-03-03"},
                },
                "statistics": [{"team": {"id": 2, "name": "USA", "national": True}}],
            }
        ]
    }
    ref = store.store(
        resource="players",
        query_key="season=2026&team=2",
        payload=payload,
        fetched_at="2026-06-03T12:00:00+00:00",
    )
    register_raw_payload(database, ref)

    summary = persist_all_registered_players_payloads(
        database,
        normalized_at="2026-06-03T12:05:00+00:00",
    )

    assert summary.raw_payload_count == 1
    assert database.fetch_one("SELECT COUNT(*) AS count FROM players")["count"] == 1


def test_persist_lineups_payload_upserts_appearances_without_duplicates(
    tmp_path: Path,
) -> None:
    database = Database(tmp_path / "lineups.sqlite3")
    database.initialize()
    first_payload = {
        "response": [
            {
                "team": {"id": 1, "name": "Canada", "national": True},
                "startXI": [
                    {"player": {"id": 101, "name": "Alpha One", "number": 9, "pos": "F", "grid": "1:1"}}
                ],
                "substitutes": [
                    {"player": {"id": 102, "name": "Beta Two", "number": 18, "pos": "M", "grid": None}}
                ],
            }
        ]
    }
    second_payload = {
        "response": [
            {
                "team": {"id": 1, "name": "Canada", "national": True},
                "startXI": [
                    {"player": {"id": 101, "name": "Alpha One", "number": 9, "pos": "F", "grid": "1:1"}},
                    {"player": {"id": 102, "name": "Beta Two", "number": 18, "pos": "M", "grid": "2:1"}},
                ],
                "substitutes": [],
            }
        ]
    }

    persist_lineups_payload(
        database,
        "123",
        first_payload,
        observed_at="2026-06-11T18:00:00+00:00",
        normalized_at="2026-06-11T18:05:00+00:00",
    )
    persist_lineups_payload(
        database,
        "123",
        second_payload,
        observed_at="2026-06-11T19:00:00+00:00",
        normalized_at="2026-06-11T19:05:00+00:00",
    )

    counts = {
        "players": database.fetch_one("SELECT COUNT(*) AS count FROM players")["count"],
        "appearances": database.fetch_one("SELECT COUNT(*) AS count FROM appearances")[
            "count"
        ],
    }
    appearance_row = database.fetch_one(
        "SELECT * FROM appearances WHERE source_id = ?",
        ("123:1:102",),
    )

    assert counts == {"players": 2, "appearances": 2}
    assert appearance_row["started"] == 1
    assert appearance_row["observed_at"] == "2026-06-11T19:00:00+00:00"


def test_persist_all_registered_lineups_payloads_uses_fixture_query_key(
    tmp_path: Path,
) -> None:
    database = Database(tmp_path / "lineups-registry.sqlite3")
    database.initialize()
    store = RawResponseStore(tmp_path / "raw")
    payload = {
        "response": [
            {
                "team": {"id": 5, "name": "Mexico", "national": True},
                "startXI": [
                    {"player": {"id": 501, "name": "Uno", "number": 7, "pos": "F", "grid": "1:1"}}
                ],
                "substitutes": [],
            }
        ]
    }
    ref = store.store(
        resource="lineups",
        query_key="fixture=999",
        payload=payload,
        fetched_at="2026-06-10T14:00:00+00:00",
    )
    register_raw_payload(database, ref)

    summary = persist_all_registered_lineups_payloads(
        database,
        normalized_at="2026-06-10T14:05:00+00:00",
    )

    assert summary.raw_payload_count == 1
    assert database.fetch_one("SELECT COUNT(*) AS count FROM appearances")["count"] == 1
