from __future__ import annotations

import json
from pathlib import Path

from worldcup_jepa.db.session import Database
from worldcup_jepa.evaluation.outcomes import evaluate_decoder
from worldcup_jepa.training.train_decoders import (
    DecoderTrainingConfig,
    train_decoders,
)
from worldcup_jepa.training.train_jepa import (
    JepaTrainingConfig,
    build_default_jepa_model,
)
from worldcup_jepa.training_data.dataset import TrainingSampleDataset
from worldcup_jepa.training_data.generate_samples import TrainingSample


def make_dataset(database: Database) -> TrainingSampleDataset:
    for index, (home_score, away_score, result) in enumerate(
        [(2, 1, "home_win"), (1, 1, "draw"), (0, 2, "away_win")]
    ):
        sample = TrainingSample(
            sample_id=f"m{index}@2026-06-11T20:00:00+00:00",
            match_id=f"m{index}",
            cutoff_at="2026-06-11T20:00:00+00:00",
            world_state={
                "team_ids": ["A", "C"],
                "player_ids": ["101"],
                "matches": [
                    {
                        "source_id": f"m-past-{index}",
                        "home_team_id": "A",
                        "away_team_id": "B",
                        "home_score": 1,
                        "away_score": 0,
                    }
                ],
                "appearances": [
                    {
                        "player_id": "101",
                        "team_id": "A",
                        "started": 1,
                        "minutes": 90,
                    }
                ],
                "availability_records": [
                    {"player_id": "101", "team_id": "A", "status": "injury"}
                ],
                "squad_memberships": [{"player_id": "101", "team_id": "A"}],
                "player_match_stats": [
                    {
                        "player_id": "101",
                        "team_id": "A",
                        "minutes": 90,
                        "goals_total": 1,
                        "assists": 0,
                        "passes_total": 20,
                        "tackles_total": 1,
                        "duels_won": 3,
                        "cards_yellow": 0,
                        "cards_red": 0,
                        "rating": 7.1,
                    }
                ],
                "team_match_stats": [{"team_id": "A", "stat_numeric_value": 5.0}],
                "standings": [
                    {
                        "team_id": "A",
                        "rank": 1,
                        "points": 3,
                        "goals_diff": 1,
                        "observed_at": "2026-06-01T22:00:00+00:00",
                    }
                ],
                "summary": {
                    "match_count": 1,
                    "appearance_count": 1,
                    "availability_count": 1,
                    "squad_membership_count": 1,
                    "player_match_stat_count": 1,
                    "team_match_stat_count": 1,
                    "standings_count": 1,
                    "team_count": 2,
                    "player_count": 1,
                },
            },
            game_context={
                "match_id": f"m{index}",
                "home_team_id": "A",
                "away_team_id": "C",
                "is_neutral": False,
                "season": "2026",
                "stage": "Group Stage - 1",
            },
            outcome_state={
                "match_id": f"m{index}",
                "home_score": home_score,
                "away_score": away_score,
                "goal_difference": home_score - away_score,
                "result": result,
                "appearances": [{"player_id": "101", "team_id": "A"}],
                "player_match_stats": [
                    {
                        "player_id": "101",
                        "team_id": "A",
                        "minutes": 90,
                        "rating": 7.4,
                        "goals_total": home_score,
                        "assists": 0,
                        "passes_total": 22,
                        "tackles_total": 1,
                        "duels_won": 4,
                        "cards_yellow": 0,
                        "cards_red": 0,
                        "captain": 1,
                        "substitute": 0,
                    }
                ],
                "team_match_stats": [
                    {"team_id": "A", "stat_numeric_value": float(home_score)},
                    {"team_id": "C", "stat_numeric_value": float(away_score)},
                ],
            },
        )
        database.execute(
            """
            INSERT INTO training_samples (
                sample_id, match_id, cutoff_at, world_state_json, game_context_json, outcome_state_json, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                sample.sample_id,
                sample.match_id,
                sample.cutoff_at,
                json.dumps(sample.world_state),
                json.dumps(sample.game_context),
                json.dumps(sample.outcome_state),
                "2026-06-12T00:00:00+00:00",
            ),
        )
    return TrainingSampleDataset.from_database(database)


def test_evaluate_decoder_returns_metrics_and_calibration_summary(
    tmp_path: Path,
) -> None:
    database = Database(tmp_path / "evaluation.sqlite3")
    database.initialize()
    dataset = make_dataset(database)
    model = build_default_jepa_model(
        JepaTrainingConfig(
            latent_dim=16,
            hidden_dim=32,
            num_layers=1,
            num_heads=4,
            mlp_ratio=2,
            dropout=0.0,
        )
    )
    decoder_config = DecoderTrainingConfig(
        latent_dim=16,
        hidden_dim=32,
        dropout=0.0,
        epochs=1,
        batch_size=2,
    )
    decoder_result = train_decoders(model, dataset, config=decoder_config)

    metrics = evaluate_decoder(
        model,
        decoder_result["decoder"],
        dataset,
        batch_size=2,
        num_bins=5,
    )

    assert metrics.sample_count == 3
    assert 0.0 <= metrics.wdl_accuracy <= 1.0
    assert metrics.wdl_nll >= 0.0
    assert metrics.wdl_brier >= 0.0
    assert metrics.expected_goals_rmse >= 0.0
    assert metrics.goal_difference_rmse >= 0.0
    assert 0.0 <= metrics.expected_calibration_error <= 1.0
    assert len(metrics.calibration_bins) == 5
