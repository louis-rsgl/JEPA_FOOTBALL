from __future__ import annotations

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


def make_sample(
    *,
    sample_id: str,
    match_id: str,
    team_ids: list[str],
    player_ids: list[str],
) -> TrainingSample:
    world_state = {
        "team_ids": team_ids,
        "player_ids": player_ids,
        "matches": [
            {
                "source_id": "m-past",
                "home_team_id": team_ids[0],
                "away_team_id": "B",
                "home_score": 1,
                "away_score": 0,
            }
        ],
        "appearances": [
            {
                "source_id": f"appearance:{player_id}",
                "player_id": player_id,
                "team_id": team_ids[0],
                "started": 1,
                "minutes": 90,
            }
            for player_id in player_ids
        ],
        "availability_records": [
            {
                "source_id": "availability:101",
                "player_id": player_ids[0],
                "team_id": team_ids[0],
                "status": "injury",
            }
        ],
        "squad_memberships": [
            {
                "source_id": f"squad:{player_id}",
                "player_id": player_id,
                "team_id": team_ids[0],
                "age": 25,
            }
            for player_id in player_ids
        ],
        "player_match_stats": [
            {
                "source_id": f"m-past:{team_ids[0]}:{player_id}",
                "match_id": "m-past",
                "player_id": player_id,
                "team_id": team_ids[0],
                "minutes": 90,
                "goals_total": 1 if index == 0 else 0,
                "assists": 1 if index == 1 else 0,
                "cards_yellow": 0,
                "cards_red": 0,
                "passes_total": 20 + index,
                "tackles_total": index,
                "duels_won": 3 + index,
                "rating": 7.0 + (0.1 * index),
            }
            for index, player_id in enumerate(player_ids)
        ],
        "team_match_stats": [
            {
                "source_id": f"m-past:{team_ids[0]}:shots",
                "team_id": team_ids[0],
                "stat_numeric_value": 5.0,
            }
        ],
        "standings": [
            {
                "source_id": f"standing:{team_ids[0]}",
                "team_id": team_ids[0],
                "rank": 1,
                "points": 3,
                "goals_diff": 1,
                "observed_at": "2026-06-01T22:00:00+00:00",
            }
        ],
        "summary": {
            "match_count": 1,
            "appearance_count": len(player_ids),
            "availability_count": 1,
            "squad_membership_count": len(player_ids),
            "player_match_stat_count": len(player_ids),
            "team_match_stat_count": 1,
            "standings_count": 1,
            "team_count": len(team_ids),
            "player_count": len(player_ids),
        },
    }
    game_context = {
        "match_id": match_id,
        "home_team_id": team_ids[0],
        "away_team_id": team_ids[1],
        "is_neutral": False,
        "season": "2026",
        "stage": "Group Stage - 1",
    }
    outcome_state = {
        "match_id": match_id,
        "home_score": 2,
        "away_score": 1,
        "goal_difference": 1,
        "result": "home_win",
        "appearances": [
            {
                "source_id": f"outcome-appearance:{player_id}",
                "player_id": player_id,
                "team_id": team_ids[0],
            }
            for player_id in player_ids
        ],
        "player_match_stats": [
            {
                "source_id": f"{match_id}:{team_ids[0]}:{player_id}",
                "match_id": match_id,
                "player_id": player_id,
                "team_id": team_ids[0],
                "minutes": 90,
                "rating": 7.4,
                "goals_total": 1 if index == 0 else 0,
                "assists": 0,
                "passes_total": 22,
                "tackles_total": 1,
                "duels_won": 4,
                "cards_yellow": 0,
                "cards_red": 0,
                "captain": 1 if index == 0 else 0,
                "substitute": 0,
            }
            for index, player_id in enumerate(player_ids)
        ],
        "team_match_stats": [
            {
                "source_id": f"{match_id}:{team_ids[0]}:shots",
                "team_id": team_ids[0],
                "stat_numeric_value": 7.0,
            },
            {
                "source_id": f"{match_id}:{team_ids[1]}:shots",
                "team_id": team_ids[1],
                "stat_numeric_value": 3.0,
            },
        ],
    }
    return TrainingSample(
        sample_id=sample_id,
        match_id=match_id,
        cutoff_at="2026-06-11T20:00:00+00:00",
        world_state=world_state,
        game_context=game_context,
        outcome_state=outcome_state,
    )


def test_tensorize_training_sample_produces_expected_shapes_and_indices() -> None:
    sample = make_sample(
        sample_id="m-target@2026-06-11T20:00:00+00:00",
        match_id="m-target",
        team_ids=["A", "C"],
        player_ids=["101"],
    )

    tensorized = tensorize_training_sample(sample)

    assert tensorized.world.team_features.shape == (2, len(WORLD_TEAM_FEATURES))
    assert tensorized.world.player_features.shape == (1, len(WORLD_PLAYER_FEATURES))
    assert tensorized.world.summary_features.shape == (len(WORLD_SUMMARY_FEATURES),)
    assert tensorized.game.features.shape == (len(GAME_FEATURES),)
    assert tensorized.game.home_team_index == 0
    assert tensorized.game.away_team_index == 1
    assert tensorized.outcome.team_features.shape == (2, len(OUTCOME_TEAM_FEATURES))
    assert tensorized.outcome.player_features.shape == (1, len(OUTCOME_PLAYER_FEATURES))
    assert tensorized.outcome.summary_features.shape == (len(OUTCOME_SUMMARY_FEATURES),)

    assert tensorized.world.summary_features[0].item() == 1.0
    assert tensorized.world.player_features[0][0].item() == 1.0
    assert tensorized.outcome.summary_features[3].item() == 1.0


def test_collate_tensorized_samples_pads_entity_axes() -> None:
    first = tensorize_training_sample(
        make_sample(
            sample_id="m1@2026-06-11T20:00:00+00:00",
            match_id="m1",
            team_ids=["A", "C"],
            player_ids=["101"],
        )
    )
    second = tensorize_training_sample(
        make_sample(
            sample_id="m2@2026-06-12T20:00:00+00:00",
            match_id="m2",
            team_ids=["A", "D", "E"],
            player_ids=["101", "102"],
        )
    )

    batch = collate_tensorized_samples([first, second])

    assert batch.world_team_features.shape == (2, 3, len(WORLD_TEAM_FEATURES))
    assert batch.world_player_features.shape == (2, 2, len(WORLD_PLAYER_FEATURES))
    assert batch.outcome_team_features.shape == (2, 2, len(OUTCOME_TEAM_FEATURES))
    assert batch.outcome_player_features.shape == (2, 2, len(OUTCOME_PLAYER_FEATURES))
    assert batch.world_team_mask.tolist() == [[True, True, False], [True, True, True]]
    assert batch.world_player_mask.tolist() == [[True, False], [True, True]]
