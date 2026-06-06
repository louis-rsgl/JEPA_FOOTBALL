from __future__ import annotations

import json
from pathlib import Path

from worldcup_jepa.db.session import Database
from worldcup_jepa.training.train_jepa import (
    JepaTrainer,
    JepaTrainingConfig,
    build_default_jepa_model,
    build_optimizer,
    train_jepa_dataset,
    train_jepa_epoch,
    train_jepa_step,
)
from worldcup_jepa.training_data.dataset import TrainingSampleDataset
from worldcup_jepa.training_data.generate_samples import TrainingSample
from worldcup_jepa.training_data.tensorize import (
    collate_tensorized_samples,
    tensorize_training_sample,
)


def make_batch():
    sample = TrainingSample(
        sample_id="m1@2026-06-11T20:00:00+00:00",
        match_id="m1",
        cutoff_at="2026-06-11T20:00:00+00:00",
        world_state={
            "team_ids": ["A", "C"],
            "player_ids": ["101"],
            "matches": [{"source_id": "m-past", "home_team_id": "A", "away_team_id": "B", "home_score": 1, "away_score": 0}],
            "appearances": [{"player_id": "101", "team_id": "A", "started": 1, "minutes": 90}],
            "availability_records": [{"player_id": "101", "team_id": "A", "status": "injury"}],
            "squad_memberships": [{"player_id": "101", "team_id": "A"}],
            "player_match_stats": [{"player_id": "101", "team_id": "A", "minutes": 90, "goals_total": 1, "assists": 0, "passes_total": 20, "tackles_total": 1, "duels_won": 3, "cards_yellow": 0, "cards_red": 0, "rating": 7.1}],
            "team_match_stats": [{"team_id": "A", "stat_numeric_value": 5.0}],
            "standings": [{"team_id": "A", "rank": 1, "points": 3, "goals_diff": 1, "observed_at": "2026-06-01T22:00:00+00:00"}],
            "summary": {"match_count": 1, "appearance_count": 1, "availability_count": 1, "squad_membership_count": 1, "player_match_stat_count": 1, "team_match_stat_count": 1, "standings_count": 1, "team_count": 2, "player_count": 1},
        },
        game_context={
            "match_id": "m1",
            "home_team_id": "A",
            "away_team_id": "C",
            "is_neutral": False,
            "season": "2026",
            "stage": "Group Stage - 1",
        },
        outcome_state={
            "match_id": "m1",
            "home_score": 2,
            "away_score": 1,
            "goal_difference": 1,
            "result": "home_win",
            "appearances": [{"player_id": "101", "team_id": "A"}],
            "player_match_stats": [{"player_id": "101", "team_id": "A", "minutes": 90, "rating": 7.4, "goals_total": 1, "assists": 0, "passes_total": 22, "tackles_total": 1, "duels_won": 4, "cards_yellow": 0, "cards_red": 0, "captain": 1, "substitute": 0}],
            "team_match_stats": [{"team_id": "A", "stat_numeric_value": 7.0}, {"team_id": "C", "stat_numeric_value": 3.0}],
        },
    )
    return collate_tensorized_samples([tensorize_training_sample(sample)])


def test_train_jepa_step_runs_backward_and_updates_optimizer() -> None:
    batch = make_batch()
    config = JepaTrainingConfig(
        latent_dim=16,
        hidden_dim=32,
        num_layers=1,
        num_heads=4,
        mlp_ratio=2,
        dropout=0.0,
    )
    model = build_default_jepa_model(config)
    optimizer = build_optimizer(model, config)

    losses = train_jepa_step(model, batch, optimizer)

    assert set(losses) == {
        "total",
        "predictor_total",
        "predictor_l2",
        "predictor_cosine",
        "predictor_variance",
        "anchor_total",
        "anchor_l2",
        "anchor_cosine",
        "anchor_variance",
    }
    assert losses["total"] >= 0.0


def test_training_sample_dataset_from_database_and_epoch_loop(tmp_path: Path) -> None:
    database = Database(tmp_path / "samples.sqlite3")
    database.initialize()
    sample = TrainingSample(
        sample_id="m1@2026-06-11T20:00:00+00:00",
        match_id="m1",
        cutoff_at="2026-06-11T20:00:00+00:00",
        world_state={
            "team_ids": ["A", "C"],
            "player_ids": ["101"],
            "matches": [{"source_id": "m-past", "home_team_id": "A", "away_team_id": "B", "home_score": 1, "away_score": 0}],
            "appearances": [{"player_id": "101", "team_id": "A", "started": 1, "minutes": 90}],
            "availability_records": [{"player_id": "101", "team_id": "A", "status": "injury"}],
            "squad_memberships": [{"player_id": "101", "team_id": "A"}],
            "player_match_stats": [{"player_id": "101", "team_id": "A", "minutes": 90, "goals_total": 1, "assists": 0, "passes_total": 20, "tackles_total": 1, "duels_won": 3, "cards_yellow": 0, "cards_red": 0, "rating": 7.1}],
            "team_match_stats": [{"team_id": "A", "stat_numeric_value": 5.0}],
            "standings": [{"team_id": "A", "rank": 1, "points": 3, "goals_diff": 1, "observed_at": "2026-06-01T22:00:00+00:00"}],
            "summary": {"match_count": 1, "appearance_count": 1, "availability_count": 1, "squad_membership_count": 1, "player_match_stat_count": 1, "team_match_stat_count": 1, "standings_count": 1, "team_count": 2, "player_count": 1},
        },
        game_context={
            "match_id": "m1",
            "home_team_id": "A",
            "away_team_id": "C",
            "is_neutral": False,
            "season": "2026",
            "stage": "Group Stage - 1",
        },
        outcome_state={
            "match_id": "m1",
            "home_score": 2,
            "away_score": 1,
            "goal_difference": 1,
            "result": "home_win",
            "appearances": [{"player_id": "101", "team_id": "A"}],
            "player_match_stats": [{"player_id": "101", "team_id": "A", "minutes": 90, "rating": 7.4, "goals_total": 1, "assists": 0, "passes_total": 22, "tackles_total": 1, "duels_won": 4, "cards_yellow": 0, "cards_red": 0, "captain": 1, "substitute": 0}],
            "team_match_stats": [{"team_id": "A", "stat_numeric_value": 7.0}, {"team_id": "C", "stat_numeric_value": 3.0}],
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

    dataset = TrainingSampleDataset.from_database(database)
    assert len(dataset) == 1
    batch = next(dataset.iter_tensorized_batches(batch_size=1))
    assert batch.world_team_features.shape[0] == 1

    config = JepaTrainingConfig(
        latent_dim=16,
        hidden_dim=32,
        num_layers=1,
        num_heads=4,
        mlp_ratio=2,
        dropout=0.0,
        epochs=1,
        batch_size=1,
    )
    model = build_default_jepa_model(config)
    trainer = JepaTrainer(model, config=config)
    optimizer = build_optimizer(model, config)
    metrics = train_jepa_epoch(trainer, dataset, optimizer, batch_size=1)

    assert "total" in metrics
    assert metrics["total"] >= 0.0


def test_train_jepa_dataset_updates_ema_target(tmp_path: Path) -> None:
    database = Database(tmp_path / "samples-ema.sqlite3")
    database.initialize()
    for index in range(2):
        sample = TrainingSample(
            sample_id=f"m{index}@2026-06-11T20:00:00+00:00",
            match_id=f"m{index}",
            cutoff_at="2026-06-11T20:00:00+00:00",
            world_state={
                "team_ids": ["A", "C"],
                "player_ids": ["101"],
                "matches": [{"source_id": f"m-past-{index}", "home_team_id": "A", "away_team_id": "B", "home_score": 1, "away_score": 0}],
                "appearances": [{"player_id": "101", "team_id": "A", "started": 1, "minutes": 90}],
                "availability_records": [{"player_id": "101", "team_id": "A", "status": "injury"}],
                "squad_memberships": [{"player_id": "101", "team_id": "A"}],
                "player_match_stats": [{"player_id": "101", "team_id": "A", "minutes": 90, "goals_total": 1, "assists": 0, "passes_total": 20, "tackles_total": 1, "duels_won": 3, "cards_yellow": 0, "cards_red": 0, "rating": 7.1}],
                "team_match_stats": [{"team_id": "A", "stat_numeric_value": 5.0}],
                "standings": [{"team_id": "A", "rank": 1, "points": 3, "goals_diff": 1, "observed_at": "2026-06-01T22:00:00+00:00"}],
                "summary": {"match_count": 1, "appearance_count": 1, "availability_count": 1, "squad_membership_count": 1, "player_match_stat_count": 1, "team_match_stat_count": 1, "standings_count": 1, "team_count": 2, "player_count": 1},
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
                "home_score": 2,
                "away_score": 1,
                "goal_difference": 1,
                "result": "home_win",
                "appearances": [{"player_id": "101", "team_id": "A"}],
                "player_match_stats": [{"player_id": "101", "team_id": "A", "minutes": 90, "rating": 7.4, "goals_total": 1, "assists": 0, "passes_total": 22, "tackles_total": 1, "duels_won": 4, "cards_yellow": 0, "cards_red": 0, "captain": 1, "substitute": 0}],
                "team_match_stats": [{"team_id": "A", "stat_numeric_value": 7.0}, {"team_id": "C", "stat_numeric_value": 3.0}],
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

    dataset = TrainingSampleDataset.from_database(database)
    config = JepaTrainingConfig(
        latent_dim=16,
        hidden_dim=32,
        num_layers=1,
        num_heads=4,
        mlp_ratio=2,
        dropout=0.0,
        epochs=2,
        batch_size=1,
    )
    trainer, history = train_jepa_dataset(dataset, config=config)

    assert len(history) == 2
    assert history[0]["total"] >= 0.0
    assert trainer.target_outcome_encoder is not None
