from __future__ import annotations

from pathlib import Path

import torch

from worldcup_jepa.training.checkpoints import (
    load_training_checkpoint,
    save_training_checkpoint,
)
from worldcup_jepa.training.train_decoders import (
    DecoderTrainingConfig,
    build_decoder_heads,
    build_decoder_optimizer,
    train_decoder_step,
)
from worldcup_jepa.training.train_jepa import (
    JepaTrainer,
    JepaTrainingConfig,
    build_default_jepa_model,
    build_optimizer,
)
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
            "matches": [
                {
                    "source_id": "m-past",
                    "home_team_id": "A",
                    "away_team_id": "B",
                    "home_score": 1,
                    "away_score": 0,
                }
            ],
            "appearances": [
                {"player_id": "101", "team_id": "A", "started": 1, "minutes": 90}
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
            "player_match_stats": [
                {
                    "player_id": "101",
                    "team_id": "A",
                    "minutes": 90,
                    "rating": 7.4,
                    "goals_total": 1,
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
                {"team_id": "A", "stat_numeric_value": 7.0},
                {"team_id": "C", "stat_numeric_value": 3.0},
            ],
        },
    )
    return collate_tensorized_samples([tensorize_training_sample(sample)])


def test_training_checkpoint_roundtrip_restores_model_decoder_and_metadata(
    tmp_path: Path,
) -> None:
    batch = make_batch()
    jepa_config = JepaTrainingConfig(
        latent_dim=16,
        hidden_dim=32,
        num_layers=1,
        num_heads=4,
        mlp_ratio=2,
        dropout=0.0,
    )
    trainer = JepaTrainer(
        build_default_jepa_model(jepa_config),
        config=jepa_config,
    )
    optimizer = build_optimizer(trainer.model, jepa_config)
    trainer.step(batch, optimizer)

    decoder_config = DecoderTrainingConfig(
        latent_dim=16,
        hidden_dim=32,
        dropout=0.0,
        batch_size=1,
    )
    decoder = build_decoder_heads(decoder_config)
    decoder_optimizer = build_decoder_optimizer(decoder, decoder_config)
    train_decoder_step(
        trainer,
        decoder,
        batch,
        decoder_optimizer,
        config=decoder_config,
    )

    checkpoint_path = save_training_checkpoint(
        tmp_path / "checkpoint.pt",
        trainer,
        decoder=decoder,
        optimizer=optimizer,
        decoder_optimizer=decoder_optimizer,
        metadata={"tag": "roundtrip"},
    )
    loaded = load_training_checkpoint(checkpoint_path)

    assert loaded.metadata == {"tag": "roundtrip"}
    assert loaded.decoder is not None
    assert loaded.optimizer is not None
    assert loaded.decoder_optimizer is not None

    original_prediction = trainer.model.predict_outcome_embedding(batch)
    loaded_prediction = loaded.trainer.model.predict_outcome_embedding(batch)
    assert torch.allclose(original_prediction, loaded_prediction)

    original_decoder_outputs = decoder(original_prediction)
    loaded_decoder_outputs = loaded.decoder(loaded_prediction)
    assert torch.allclose(
        original_decoder_outputs["wdl_logits"],
        loaded_decoder_outputs["wdl_logits"],
    )
    assert torch.allclose(
        original_decoder_outputs["expected_goals"],
        loaded_decoder_outputs["expected_goals"],
    )
    assert torch.allclose(
        original_decoder_outputs["goal_difference"],
        loaded_decoder_outputs["goal_difference"],
    )
