from __future__ import annotations

from pathlib import Path

from worldcup_jepa.cli import main
from worldcup_jepa.config.settings import Settings
from worldcup_jepa.db.raw_payloads import register_raw_payload
from worldcup_jepa.db.session import Database
from worldcup_jepa.ingestion.api_football_client import RawResponseStore


def configure_env(monkeypatch, tmp_path: Path) -> tuple[Path, Path]:
    database_path = tmp_path / "cli.sqlite3"
    raw_data_dir = tmp_path / "raw"
    monkeypatch.setenv("WORLDCUP_JEPA_DATABASE_PATH", str(database_path))
    monkeypatch.setenv("WORLDCUP_JEPA_RAW_DATA_DIR", str(raw_data_dir))
    monkeypatch.setenv("WORLDCUP_JEPA_STATES_DIR", str(tmp_path / "states"))
    monkeypatch.setenv(
        "WORLDCUP_JEPA_TRAINING_SAMPLES_DIR",
        str(tmp_path / "training_samples"),
    )
    return database_path, raw_data_dir


def register_completed_fixture_payloads(
    database: Database,
    raw_data_dir: Path,
) -> None:
    store = RawResponseStore(raw_data_dir)
    first_ref = store.store(
        resource="fixtures",
        query_key="date=2026-06-01",
        fetched_at="2026-06-01T22:00:00+00:00",
        payload={
            "response": [
                {
                    "fixture": {
                        "id": 123,
                        "date": "2026-06-01T20:00:00+00:00",
                        "status": {"short": "FT"},
                        "venue": {"id": 90},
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
                    "goals": {"home": 1, "away": 0},
                }
            ]
        },
    )
    second_ref = store.store(
        resource="fixtures",
        query_key="date=2026-06-11",
        fetched_at="2026-06-11T22:00:00+00:00",
        payload={
            "response": [
                {
                    "fixture": {
                        "id": 124,
                        "date": "2026-06-11T20:00:00+00:00",
                        "status": {"short": "FT"},
                        "venue": {"id": 91},
                    },
                    "league": {
                        "id": 10,
                        "name": "FIFA World Cup",
                        "country": "World",
                        "season": 2026,
                        "round": "Group Stage - 2",
                    },
                    "teams": {
                        "home": {"id": 1, "name": "Canada", "national": True},
                        "away": {"id": 3, "name": "Brazil", "national": True},
                    },
                    "goals": {"home": 2, "away": 1},
                }
            ]
        },
    )

    register_raw_payload(database, first_ref)
    register_raw_payload(database, second_ref)


def test_settings_from_env_reads_dotenv(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("API_FOOTBALL_KEY", raising=False)
    dotenv_path = tmp_path / ".env"
    dotenv_path.write_text(
        "API_FOOTBALL_KEY=test-key\n"
        "WORLDCUP_JEPA_DATABASE_PATH=/tmp/custom.sqlite3\n",
        encoding="utf-8",
    )

    settings = Settings.from_env(project_root=tmp_path)

    assert settings.api_football_key == "test-key"
    assert settings.database_path == Path("/tmp/custom.sqlite3")


def test_cli_normalize_commands_process_registered_payloads(
    tmp_path: Path,
    monkeypatch,
) -> None:
    database_path, raw_data_dir = configure_env(monkeypatch, tmp_path)
    main(["init-db"])
    database = Database(database_path)
    store = RawResponseStore(raw_data_dir)

    fixture_ref = store.store(
        resource="fixtures",
        query_key="date=2026-06-11",
        fetched_at="2026-06-01T12:00:00+00:00",
        payload={
            "response": [
                {
                    "fixture": {
                        "id": 123,
                        "date": "2026-06-11T20:00:00+00:00",
                        "status": {"short": "NS"},
                        "venue": {"id": 90},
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
        },
    )
    player_ref = store.store(
        resource="players",
        query_key="season=2026&team=1",
        fetched_at="2026-06-02T12:00:00+00:00",
        payload={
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
        },
    )
    lineup_ref = store.store(
        resource="lineups",
        query_key="fixture=123",
        fetched_at="2026-06-10T18:00:00+00:00",
        payload={
            "response": [
                {
                    "team": {"id": 1, "name": "Canada", "national": True},
                    "startXI": [
                        {
                            "player": {
                                "id": 101,
                                "name": "Alpha One",
                                "number": 9,
                                "pos": "F",
                                "grid": "1:1",
                            }
                        }
                    ],
                    "substitutes": [],
                }
            ]
        },
    )

    register_raw_payload(database, fixture_ref)
    register_raw_payload(database, player_ref)
    register_raw_payload(database, lineup_ref)

    main(["normalize-fixtures"])
    main(["normalize-players"])
    main(["normalize-lineups"])

    assert database.fetch_one("SELECT COUNT(*) AS count FROM matches")["count"] == 1
    assert database.fetch_one("SELECT COUNT(*) AS count FROM players")["count"] == 1
    assert database.fetch_one("SELECT COUNT(*) AS count FROM appearances")["count"] == 1


def test_cli_generate_samples_batches_completed_matches(
    tmp_path: Path,
    monkeypatch,
) -> None:
    database_path, _ = configure_env(monkeypatch, tmp_path)
    output_dir = tmp_path / "samples"
    main(["init-db"])
    database = Database(database_path)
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
                "m1",
                "api-football",
                "cup",
                "2026",
                "2026-06-01T20:00:00+00:00",
                "2026-06-01T22:00:00+00:00",
                "completed",
                "group",
                "1",
                "A",
                "B",
                1,
                0,
                0,
                "2026-06-01T22:00:00+00:00",
                "2026-06-01T22:00:00+00:00",
                1,
            ),
            (
                "m2",
                "api-football",
                "cup",
                "2026",
                "2026-06-07T20:00:00+00:00",
                "2026-06-07T22:00:00+00:00",
                "scheduled",
                "group",
                "2",
                "A",
                "C",
                None,
                None,
                0,
                "2026-06-07T20:00:00+00:00",
                "2026-06-07T20:00:00+00:00",
                1,
            ),
        ],
    )

    main(
        [
            "generate-samples",
            "--competition-id",
            "cup",
            "--output-dir",
            str(output_dir),
        ]
    )

    assert database.fetch_one("SELECT COUNT(*) AS count FROM training_samples")["count"] == 1
    assert len(list(output_dir.glob("*.json"))) == 1


def test_cli_run_local_experiment_executes_end_to_end(
    tmp_path: Path,
    monkeypatch,
    capsys,
) -> None:
    database_path, raw_data_dir = configure_env(monkeypatch, tmp_path)
    output_dir = tmp_path / "experiment-output"
    database = Database(database_path)
    database.initialize()
    register_completed_fixture_payloads(database, raw_data_dir)

    main(
        [
            "run-local-experiment",
            "--competition-id",
            "10",
            "--sample-limit",
            "2",
            "--output-dir",
            str(output_dir),
            "--jepa-epochs",
            "1",
            "--decoder-epochs",
            "1",
            "--batch-size",
            "1",
            "--latent-dim",
            "16",
            "--hidden-dim",
            "32",
            "--num-layers",
            "1",
            "--num-heads",
            "4",
            "--mlp-ratio",
            "2",
            "--dropout",
            "0.0",
        ]
    )
    output = capsys.readouterr().out

    assert (output_dir / "experiment_summary.json").exists()
    assert len(list((output_dir / "samples").glob("*.json"))) == 2
    assert "holdout acc=" in output
    assert "rollout steps=" in output
