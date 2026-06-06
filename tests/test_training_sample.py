from __future__ import annotations

from pathlib import Path

from worldcup_jepa.db.session import Database
from worldcup_jepa.training_data.generate_samples import (
    generate_training_sample,
    generate_training_samples,
)


def test_generate_training_sample_respects_temporal_cutoff(tmp_path: Path) -> None:
    database = Database(tmp_path / "test.sqlite3")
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
                "wcq",
                "2025",
                "2025-09-01T18:00:00+00:00",
                "2025-09-01T20:00:00+00:00",
                "completed",
                "qualifier",
                "venue-1",
                "A",
                "B",
                2,
                1,
                0,
                "2025-09-01T20:00:00+00:00",
                "2025-09-01T20:00:00+00:00",
                1,
            ),
            (
                "m-target",
                "api-football",
                "world-cup",
                "2026",
                "2026-06-11T20:00:00+00:00",
                "2026-06-11T22:00:00+00:00",
                "completed",
                "group",
                "venue-2",
                "A",
                "C",
                1,
                1,
                1,
                "2026-06-11T22:00:00+00:00",
                "2026-06-11T22:00:00+00:00",
                1,
            ),
        ],
    )
    database.executemany(
        """
        INSERT INTO appearances (
            source_id, source_name, match_id, player_id, team_id, started, minutes, position,
            shirt_number, observed_at, created_at, updated_at, data_version, metadata_json
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        [
            (
                "a-past-1",
                "api-football",
                "m-past",
                "p1",
                "A",
                1,
                90,
                "FW",
                9,
                "2025-09-01T20:00:00+00:00",
                "2025-09-01T20:00:00+00:00",
                "2025-09-01T20:00:00+00:00",
                1,
                "{}",
            ),
            (
                "a-target-1",
                "api-football",
                "m-target",
                "p2",
                "A",
                1,
                90,
                "MF",
                8,
                "2026-06-11T22:00:00+00:00",
                "2026-06-11T22:00:00+00:00",
                "2026-06-11T22:00:00+00:00",
                1,
                "{}",
            ),
        ],
    )

    sample = generate_training_sample(database, "m-target")

    assert sample.cutoff_at == "2026-06-11T20:00:00+00:00"
    assert [match["source_id"] for match in sample.world_state["matches"]] == ["m-past"]
    assert [appearance["source_id"] for appearance in sample.world_state["appearances"]] == [
        "a-past-1"
    ]
    assert sample.outcome_state["result"] == "draw"


def test_generate_training_samples_batches_completed_matches_only(
    tmp_path: Path,
) -> None:
    database = Database(tmp_path / "batch.sqlite3")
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
                "2026-06-05T20:00:00+00:00",
                "2026-06-05T22:00:00+00:00",
                "completed",
                "group",
                "2",
                "A",
                "C",
                2,
                1,
                0,
                "2026-06-05T22:00:00+00:00",
                "2026-06-05T22:00:00+00:00",
                1,
            ),
            (
                "m3",
                "api-football",
                "cup",
                "2026",
                "2026-06-10T20:00:00+00:00",
                "2026-06-10T20:00:00+00:00",
                "scheduled",
                "group",
                "3",
                "A",
                "D",
                None,
                None,
                0,
                "2026-06-10T20:00:00+00:00",
                "2026-06-10T20:00:00+00:00",
                1,
            ),
        ],
    )

    result = generate_training_samples(
        database,
        competition_id="cup",
        output_dir=tmp_path / "samples",
    )

    assert result.count == 2
    assert database.fetch_one("SELECT COUNT(*) AS count FROM training_samples")["count"] == 2
    assert sorted(path.name for path in result.output_paths) == sorted(
        [
            "m1-2026-06-01T20-00-00-00-00.json",
            "m2-2026-06-05T20-00-00-00-00.json",
        ]
    )


def test_generate_training_sample_includes_enriched_player_context(
    tmp_path: Path,
) -> None:
    database = Database(tmp_path / "enriched.sqlite3")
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
                "m-target",
                "api-football",
                "cup",
                "2026",
                "2026-06-11T20:00:00+00:00",
                "2026-06-11T22:00:00+00:00",
                "completed",
                "group",
                "2",
                "A",
                "C",
                2,
                1,
                0,
                "2026-06-11T22:00:00+00:00",
                "2026-06-11T22:00:00+00:00",
                1,
            ),
        ],
    )
    database.execute(
        """
        INSERT INTO availability_records (
            source_id, source_name, player_id, team_id, status, start_at, end_at,
            observed_at, created_at, updated_at, data_version, metadata_json
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            "availability:101:A:123:injury:hamstring:2026-06-10t12-00-00-00-00",
            "api-football",
            "101",
            "A",
            "injury",
            "2026-06-11T20:00:00+00:00",
            None,
            "2026-06-10T12:00:00+00:00",
            "2026-06-10T12:00:00+00:00",
            "2026-06-10T12:00:00+00:00",
            1,
            "{}",
        ),
    )
    database.execute(
        """
        INSERT INTO squad_memberships (
            source_id, source_name, team_id, player_id, shirt_number, position, age,
            observed_at, created_at, updated_at, data_version, metadata_json
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            "squad:A:101:2026-06-09t12-00-00-00-00",
            "api-football",
            "A",
            "101",
            9,
            "Forward",
            25,
            "2026-06-09T12:00:00+00:00",
            "2026-06-09T12:00:00+00:00",
            "2026-06-09T12:00:00+00:00",
            1,
            "{}",
        ),
    )
    database.executemany(
        """
        INSERT INTO player_match_stats (
            source_id, source_name, match_id, team_id, player_id, minutes, shirt_number,
            position, rating, captain, substitute, offsides, shots_total, shots_on,
            goals_total, goals_conceded, assists, saves, passes_total, passes_key,
            passes_accuracy, tackles_total, tackles_blocks, tackles_interceptions,
            duels_total, duels_won, dribbles_attempts, dribbles_success, fouls_drawn,
            fouls_committed, cards_yellow, cards_red, penalty_won, penalty_committed,
            penalty_scored, penalty_missed, penalty_saved, observed_at, created_at,
            updated_at, data_version, metadata_json
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        [
            (
                "m-past:A:101",
                "api-football",
                "m-past",
                "A",
                "101",
                90,
                9,
                "F",
                7.0,
                1,
                0,
                0,
                2,
                1,
                1,
                0,
                0,
                0,
                20,
                2,
                15,
                1,
                0,
                0,
                5,
                3,
                4,
                2,
                1,
                2,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                "2026-06-01T22:05:00+00:00",
                "2026-06-01T22:05:00+00:00",
                "2026-06-01T22:05:00+00:00",
                1,
                "{}",
            ),
            (
                "m-target:A:101",
                "api-football",
                "m-target",
                "A",
                "101",
                90,
                9,
                "F",
                7.5,
                1,
                0,
                0,
                3,
                2,
                1,
                0,
                1,
                0,
                25,
                3,
                20,
                2,
                0,
                1,
                6,
                4,
                5,
                3,
                1,
                1,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                "2026-06-11T22:05:00+00:00",
                "2026-06-11T22:05:00+00:00",
                "2026-06-11T22:05:00+00:00",
                1,
                "{}",
            ),
        ],
    )

    sample = generate_training_sample(database, "m-target")

    assert [row["player_id"] for row in sample.world_state["availability_records"]] == ["101"]
    assert [row["player_id"] for row in sample.world_state["squad_memberships"]] == ["101"]
    assert [row["match_id"] for row in sample.world_state["player_match_stats"]] == ["m-past"]
    assert [row["match_id"] for row in sample.outcome_state["player_match_stats"]] == ["m-target"]
