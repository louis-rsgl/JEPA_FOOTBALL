from __future__ import annotations

from pathlib import Path

from worldcup_jepa.db.raw_payloads import list_raw_payloads, register_raw_payload
from worldcup_jepa.db.session import Database
from worldcup_jepa.ingestion.api_football_client import RawResponseStore
from worldcup_jepa.normalization.persist_fixtures import (
    persist_all_registered_fixture_payloads,
    persist_fixture_payload,
)


def test_register_raw_payload_ignores_duplicate_sha(tmp_path: Path) -> None:
    database = Database(tmp_path / "registry.sqlite3")
    database.initialize()
    store = RawResponseStore(tmp_path / "raw")
    payload = {"response": []}

    first = store.store(
        resource="fixtures",
        query_key="date=2026-06-11",
        payload=payload,
        fetched_at="2026-06-01T12:00:00+00:00",
    )
    second = store.store(
        resource="fixtures",
        query_key="date=2026-06-11",
        payload=payload,
        fetched_at="2026-06-01T12:00:00+00:00",
    )

    register_raw_payload(database, first)
    register_raw_payload(database, second)

    rows = list_raw_payloads(database, resource="fixtures")
    assert len(rows) == 1
    assert rows[0].payload_sha256 == first.payload_sha256


def test_persist_fixture_payload_upserts_matches_teams_and_competitions(
    tmp_path: Path,
) -> None:
    database = Database(tmp_path / "fixtures.sqlite3")
    database.initialize()

    first_payload = {
        "response": [
            {
                "fixture": {
                    "id": 123,
                    "date": "2026-06-11T20:00:00+00:00",
                    "status": {"short": "NS"},
                    "venue": {"id": 77},
                },
                "league": {
                    "id": 10,
                    "name": "FIFA World Cup",
                    "country": "World",
                    "season": 2026,
                    "round": "Group Stage - 1",
                },
                "teams": {
                    "home": {"id": 1, "name": "Canada", "national": True},
                    "away": {"id": 2, "name": "Japan", "national": True},
                },
                "goals": {"home": None, "away": None},
            }
        ]
    }
    second_payload = {
        "response": [
            {
                "fixture": {
                    "id": 123,
                    "date": "2026-06-11T20:00:00+00:00",
                    "status": {"short": "FT"},
                    "venue": {"id": 77},
                },
                "league": {
                    "id": 10,
                    "name": "FIFA World Cup",
                    "country": "World",
                    "season": 2026,
                    "round": "Group Stage - 1",
                },
                "teams": {
                    "home": {"id": 1, "name": "Canada", "national": True},
                    "away": {"id": 2, "name": "Japan", "national": True},
                },
                "goals": {"home": 2, "away": 1},
            }
        ]
    }

    persist_fixture_payload(
        database,
        first_payload,
        observed_at="2026-06-01T12:00:00+00:00",
        normalized_at="2026-06-01T12:05:00+00:00",
    )
    created_at_before = database.fetch_one(
        "SELECT created_at FROM matches WHERE source_id = ?",
        ("123",),
    )["created_at"]

    persist_fixture_payload(
        database,
        second_payload,
        observed_at="2026-06-11T22:00:00+00:00",
        normalized_at="2026-06-11T22:05:00+00:00",
    )

    counts = {
        "teams": database.fetch_one("SELECT COUNT(*) AS count FROM teams")["count"],
        "competitions": database.fetch_one(
            "SELECT COUNT(*) AS count FROM competitions"
        )["count"],
        "matches": database.fetch_one("SELECT COUNT(*) AS count FROM matches")["count"],
    }
    match_row = database.fetch_one("SELECT * FROM matches WHERE source_id = ?", ("123",))
    team_row = database.fetch_one("SELECT * FROM teams WHERE source_id = ?", ("1",))

    assert counts == {"teams": 2, "competitions": 1, "matches": 1}
    assert match_row["status"] == "completed"
    assert match_row["home_score"] == 2
    assert match_row["away_score"] == 1
    assert match_row["observed_at"] == "2026-06-11T22:00:00+00:00"
    assert match_row["created_at"] == created_at_before
    assert team_row["is_national_team"] == 1


def test_persist_all_registered_fixture_payloads_reads_registry(tmp_path: Path) -> None:
    database = Database(tmp_path / "normalize.sqlite3")
    database.initialize()
    store = RawResponseStore(tmp_path / "raw")
    payload = {
        "response": [
            {
                "fixture": {
                    "id": 999,
                    "date": "2026-06-20T20:00:00+00:00",
                    "status": {"short": "NS"},
                    "venue": {"id": 50},
                },
                "league": {
                    "id": 40,
                    "name": "Friendly International",
                    "country": "World",
                    "season": 2026,
                    "round": "Friendly",
                },
                "teams": {
                    "home": {"id": 5, "name": "Mexico", "national": True},
                    "away": {"id": 6, "name": "USA", "national": True},
                },
                "goals": {"home": None, "away": None},
            }
        ]
    }
    ref = store.store(
        resource="fixtures",
        query_key="date=2026-06-20",
        payload=payload,
        fetched_at="2026-06-10T12:00:00+00:00",
    )
    register_raw_payload(database, ref)

    summary = persist_all_registered_fixture_payloads(
        database,
        normalized_at="2026-06-10T12:05:00+00:00",
    )

    assert summary.raw_payload_count == 1
    assert database.fetch_one("SELECT COUNT(*) AS count FROM matches")["count"] == 1
