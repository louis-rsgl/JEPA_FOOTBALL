from __future__ import annotations

from worldcup_jepa.models.decoders import OutcomeDecoderConfig, OutcomeDecoderHeads
from worldcup_jepa.models.game_conditioner import (
    GameContextConditioner,
    GameContextConditionerConfig,
)
from worldcup_jepa.models.jepa_model import JepaModel
from worldcup_jepa.models.outcome_encoder import OutcomeEncoder, OutcomeEncoderConfig
from worldcup_jepa.models.predictor import JepaPredictor, PredictorConfig
from worldcup_jepa.models.world_encoder import WorldStateEncoder, WorldStateEncoderConfig
from worldcup_jepa.training_data.generate_samples import TrainingSample
from worldcup_jepa.training_data.tensorize import (
    GAME_FEATURES,
    OUTCOME_PLAYER_FEATURES,
    OUTCOME_SUMMARY_FEATURES,
    OUTCOME_TEAM_FEATURES,
    WORLD_PLAYER_FEATURES,
    WORLD_SUMMARY_FEATURES,
    WORLD_TEAM_FEATURES,
    collate_tensorized_samples,
    tensorize_training_sample,
)


def make_tensorized_batch():
    sample_one = TrainingSample(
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
    sample_two = TrainingSample(
        sample_id="m2@2026-06-12T20:00:00+00:00",
        match_id="m2",
        cutoff_at="2026-06-12T20:00:00+00:00",
        world_state={
            "team_ids": ["A", "D", "E"],
            "player_ids": ["101", "102"],
            "matches": [{"source_id": "m-past-2", "home_team_id": "A", "away_team_id": "D", "home_score": 0, "away_score": 0}],
            "appearances": [{"player_id": "101", "team_id": "A", "started": 1, "minutes": 90}, {"player_id": "102", "team_id": "A", "started": 0, "minutes": 30}],
            "availability_records": [{"player_id": "101", "team_id": "A", "status": "suspension"}],
            "squad_memberships": [{"player_id": "101", "team_id": "A"}, {"player_id": "102", "team_id": "A"}],
            "player_match_stats": [{"player_id": "101", "team_id": "A", "minutes": 90, "goals_total": 0, "assists": 1, "passes_total": 18, "tackles_total": 2, "duels_won": 5, "cards_yellow": 1, "cards_red": 0, "rating": 6.9}, {"player_id": "102", "team_id": "A", "minutes": 30, "goals_total": 0, "assists": 0, "passes_total": 10, "tackles_total": 0, "duels_won": 2, "cards_yellow": 0, "cards_red": 0, "rating": 6.5}],
            "team_match_stats": [{"team_id": "A", "stat_numeric_value": 4.0}],
            "standings": [{"team_id": "A", "rank": 2, "points": 4, "goals_diff": 1, "observed_at": "2026-06-05T22:00:00+00:00"}],
            "summary": {"match_count": 1, "appearance_count": 2, "availability_count": 1, "squad_membership_count": 2, "player_match_stat_count": 2, "team_match_stat_count": 1, "standings_count": 1, "team_count": 3, "player_count": 2},
        },
        game_context={
            "match_id": "m2",
            "home_team_id": "A",
            "away_team_id": "D",
            "is_neutral": True,
            "season": "2026",
            "stage": "Quarter Final",
        },
        outcome_state={
            "match_id": "m2",
            "home_score": 0,
            "away_score": 0,
            "goal_difference": 0,
            "result": "draw",
            "appearances": [{"player_id": "101", "team_id": "A"}, {"player_id": "102", "team_id": "A"}],
            "player_match_stats": [
                {"player_id": "101", "team_id": "A", "minutes": 90, "rating": 6.8, "goals_total": 0, "assists": 0, "passes_total": 19, "tackles_total": 2, "duels_won": 4, "cards_yellow": 1, "cards_red": 0, "captain": 1, "substitute": 0},
                {"player_id": "102", "team_id": "A", "minutes": 45, "rating": 6.4, "goals_total": 0, "assists": 0, "passes_total": 12, "tackles_total": 0, "duels_won": 2, "cards_yellow": 0, "cards_red": 0, "captain": 0, "substitute": 1},
            ],
            "team_match_stats": [{"team_id": "A", "stat_numeric_value": 4.0}, {"team_id": "D", "stat_numeric_value": 4.0}],
        },
    )
    return collate_tensorized_samples(
        [tensorize_training_sample(sample_one), tensorize_training_sample(sample_two)]
    )


def test_jepa_model_forward_returns_latents_and_losses() -> None:
    batch = make_tensorized_batch()
    model = JepaModel(
        world_encoder=WorldStateEncoder(
            WorldStateEncoderConfig(
                team_feature_dim=len(WORLD_TEAM_FEATURES),
                player_feature_dim=len(WORLD_PLAYER_FEATURES),
                summary_feature_dim=len(WORLD_SUMMARY_FEATURES),
                latent_dim=32,
                num_layers=1,
                num_heads=4,
                mlp_ratio=2,
                dropout=0.0,
            )
        ),
        game_conditioner=GameContextConditioner(
            GameContextConditionerConfig(
                game_feature_dim=len(GAME_FEATURES),
                latent_dim=32,
                hidden_dim=64,
                dropout=0.0,
            )
        ),
        predictor=JepaPredictor(
            PredictorConfig(
                latent_dim=32,
                hidden_dim=64,
                dropout=0.0,
            )
        ),
        outcome_encoder=OutcomeEncoder(
            OutcomeEncoderConfig(
                team_feature_dim=len(OUTCOME_TEAM_FEATURES),
                player_feature_dim=len(OUTCOME_PLAYER_FEATURES),
                summary_feature_dim=len(OUTCOME_SUMMARY_FEATURES),
                latent_dim=32,
                num_layers=1,
                num_heads=4,
                mlp_ratio=2,
                dropout=0.0,
            )
        ),
    )

    output = model(batch)

    assert output.predicted_latent.shape == (2, 32)
    assert output.target_latent.shape == (2, 32)
    assert set(output.losses) == {"total", "l2", "cosine", "variance"}
    assert output.losses["total"].item() >= 0.0


def test_decoder_heads_return_prediction_tensors() -> None:
    batch = make_tensorized_batch()
    decoder = OutcomeDecoderHeads(
        OutcomeDecoderConfig(latent_dim=32, hidden_dim=64, dropout=0.0)
    )
    latent = batch.outcome_summary_features.new_zeros((2, 32))

    outputs = decoder(latent)

    assert outputs["wdl_logits"].shape == (2, 3)
    assert outputs["expected_goals"].shape == (2, 2)
    assert outputs["goal_difference"].shape == (2, 1)
