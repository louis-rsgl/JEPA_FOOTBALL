from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Sequence

import torch

from worldcup_jepa.training_data.generate_samples import TrainingSample


WORLD_SUMMARY_FEATURES = (
    "match_count",
    "appearance_count",
    "availability_count",
    "squad_membership_count",
    "player_match_stat_count",
    "team_match_stat_count",
    "standings_count",
    "team_count",
    "player_count",
)

WORLD_TEAM_FEATURES = (
    "match_count",
    "wins",
    "draws",
    "losses",
    "goals_for",
    "goals_against",
    "appearance_count",
    "unique_player_count",
    "availability_count",
    "squad_membership_count",
    "latest_rank",
    "latest_points",
    "latest_goals_diff",
    "team_stat_numeric_total",
)

WORLD_PLAYER_FEATURES = (
    "appearance_count",
    "started_count",
    "appearance_minutes_sum",
    "stat_minutes_sum",
    "goals_sum",
    "assists_sum",
    "yellow_cards_sum",
    "red_cards_sum",
    "passes_total_sum",
    "tackles_total_sum",
    "duels_won_sum",
    "squad_membership_count",
    "availability_count",
    "injury_count",
    "suspension_count",
    "latest_rating",
)

GAME_FEATURES = (
    "is_neutral",
    "season",
    "stage_is_group",
    "stage_is_round_of_16",
    "stage_is_quarterfinal",
    "stage_is_semifinal",
    "stage_is_final",
    "stage_is_qualifier",
    "stage_is_knockout",
)

OUTCOME_SUMMARY_FEATURES = (
    "home_score",
    "away_score",
    "goal_difference",
    "home_win",
    "draw",
    "away_win",
    "appearance_count",
    "player_match_stat_count",
    "team_match_stat_count",
)

OUTCOME_TEAM_FEATURES = (
    "is_home",
    "score",
    "player_count",
    "total_minutes",
    "goals_total",
    "assists_total",
    "yellow_cards_total",
    "red_cards_total",
    "team_stat_numeric_total",
)

OUTCOME_PLAYER_FEATURES = (
    "is_home",
    "minutes",
    "rating",
    "goals_total",
    "assists",
    "passes_total",
    "tackles_total",
    "duels_won",
    "cards_yellow",
    "cards_red",
    "captain",
    "substitute",
)


@dataclass(slots=True)
class TensorizedState:
    team_ids: tuple[str, ...]
    player_ids: tuple[str, ...]
    team_features: torch.Tensor
    player_features: torch.Tensor
    summary_features: torch.Tensor


@dataclass(slots=True)
class TensorizedGameContext:
    features: torch.Tensor
    home_team_index: int
    away_team_index: int


@dataclass(slots=True)
class TensorizedTrainingSample:
    sample_id: str
    match_id: str
    world: TensorizedState
    game: TensorizedGameContext
    outcome: TensorizedState


@dataclass(slots=True)
class TensorizedBatch:
    sample_ids: list[str]
    match_ids: list[str]
    world_team_features: torch.Tensor
    world_team_mask: torch.Tensor
    world_player_features: torch.Tensor
    world_player_mask: torch.Tensor
    world_summary_features: torch.Tensor
    game_features: torch.Tensor
    home_team_indices: torch.Tensor
    away_team_indices: torch.Tensor
    outcome_team_features: torch.Tensor
    outcome_team_mask: torch.Tensor
    outcome_player_features: torch.Tensor
    outcome_player_mask: torch.Tensor
    outcome_summary_features: torch.Tensor


def _as_float(value: Any) -> float:
    if value is None:
        return 0.0
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, (int, float)):
        return float(value)
    try:
        return float(str(value).strip())
    except ValueError:
        return 0.0


def _latest_by_observed_at(rows: Sequence[dict[str, Any]]) -> dict[str, Any] | None:
    if not rows:
        return None
    return max(rows, key=lambda row: row.get("observed_at", ""))


def _build_world_summary(world_state: dict[str, Any]) -> torch.Tensor:
    summary = world_state.get("summary", {})
    return torch.tensor(
        [_as_float(summary.get(name)) for name in WORLD_SUMMARY_FEATURES],
        dtype=torch.float32,
    )


def _team_match_result(match: dict[str, Any], team_id: str) -> tuple[float, float, float, float, float]:
    home_id = match.get("home_team_id")
    away_id = match.get("away_team_id")
    home_score = _as_float(match.get("home_score"))
    away_score = _as_float(match.get("away_score"))
    if team_id == home_id:
        goals_for = home_score
        goals_against = away_score
    elif team_id == away_id:
        goals_for = away_score
        goals_against = home_score
    else:
        return 0.0, 0.0, 0.0, 0.0, 0.0

    if goals_for > goals_against:
        return 1.0, 0.0, 0.0, goals_for, goals_against
    if goals_for < goals_against:
        return 0.0, 0.0, 1.0, goals_for, goals_against
    return 0.0, 1.0, 0.0, goals_for, goals_against


def _build_world_team_state(world_state: dict[str, Any]) -> tuple[tuple[str, ...], torch.Tensor]:
    team_ids = tuple(world_state.get("team_ids", ()))
    rows: list[list[float]] = []
    matches = world_state.get("matches", [])
    appearances = world_state.get("appearances", [])
    availability_records = world_state.get("availability_records", [])
    squad_memberships = world_state.get("squad_memberships", [])
    team_match_stats = world_state.get("team_match_stats", [])
    standings = world_state.get("standings", [])

    for team_id in team_ids:
        team_matches = [
            match
            for match in matches
            if team_id in (match.get("home_team_id"), match.get("away_team_id"))
        ]
        wins = draws = losses = goals_for = goals_against = 0.0
        for match in team_matches:
            win, draw, loss, gf, ga = _team_match_result(match, team_id)
            wins += win
            draws += draw
            losses += loss
            goals_for += gf
            goals_against += ga

        team_appearances = [row for row in appearances if row.get("team_id") == team_id]
        team_availability = [
            row for row in availability_records if row.get("team_id") == team_id
        ]
        team_squads = [row for row in squad_memberships if row.get("team_id") == team_id]
        team_stats = [row for row in team_match_stats if row.get("team_id") == team_id]
        team_standings = [row for row in standings if row.get("team_id") == team_id]
        latest_standing = _latest_by_observed_at(team_standings)

        rows.append(
            [
                float(len(team_matches)),
                wins,
                draws,
                losses,
                goals_for,
                goals_against,
                float(len(team_appearances)),
                float(len({row.get("player_id") for row in team_appearances})),
                float(len(team_availability)),
                float(len(team_squads)),
                _as_float(latest_standing.get("rank") if latest_standing else 0.0),
                _as_float(latest_standing.get("points") if latest_standing else 0.0),
                _as_float(
                    latest_standing.get("goals_diff") if latest_standing else 0.0
                ),
                sum(_as_float(row.get("stat_numeric_value")) for row in team_stats),
            ]
        )

    return team_ids, torch.tensor(rows or [[0.0] * len(WORLD_TEAM_FEATURES)], dtype=torch.float32)[: len(team_ids)]


def _build_world_player_state(world_state: dict[str, Any]) -> tuple[tuple[str, ...], torch.Tensor]:
    player_ids = tuple(world_state.get("player_ids", ()))
    rows: list[list[float]] = []
    appearances = world_state.get("appearances", [])
    availability_records = world_state.get("availability_records", [])
    squad_memberships = world_state.get("squad_memberships", [])
    player_match_stats = world_state.get("player_match_stats", [])

    for player_id in player_ids:
        player_appearances = [row for row in appearances if row.get("player_id") == player_id]
        player_availability = [
            row for row in availability_records if row.get("player_id") == player_id
        ]
        player_squads = [row for row in squad_memberships if row.get("player_id") == player_id]
        player_stats = [
            row for row in player_match_stats if row.get("player_id") == player_id
        ]
        latest_stat = _latest_by_observed_at(player_stats)

        rows.append(
            [
                float(len(player_appearances)),
                float(sum(_as_float(row.get("started")) for row in player_appearances)),
                sum(_as_float(row.get("minutes")) for row in player_appearances),
                sum(_as_float(row.get("minutes")) for row in player_stats),
                sum(_as_float(row.get("goals_total")) for row in player_stats),
                sum(_as_float(row.get("assists")) for row in player_stats),
                sum(_as_float(row.get("cards_yellow")) for row in player_stats),
                sum(_as_float(row.get("cards_red")) for row in player_stats),
                sum(_as_float(row.get("passes_total")) for row in player_stats),
                sum(_as_float(row.get("tackles_total")) for row in player_stats),
                sum(_as_float(row.get("duels_won")) for row in player_stats),
                float(len(player_squads)),
                float(len(player_availability)),
                float(
                    sum(1 for row in player_availability if row.get("status") == "injury")
                ),
                float(
                    sum(
                        1 for row in player_availability if row.get("status") == "suspension"
                    )
                ),
                _as_float(latest_stat.get("rating") if latest_stat else 0.0),
            ]
        )

    return player_ids, torch.tensor(rows or [[0.0] * len(WORLD_PLAYER_FEATURES)], dtype=torch.float32)[: len(player_ids)]


def _stage_feature_map(stage: str | None) -> list[float]:
    normalized = (stage or "").lower()
    return [
        float("group" in normalized),
        float("round of 16" in normalized or "round of 1/8" in normalized),
        float("quarter" in normalized),
        float("semi" in normalized),
        float("final" in normalized and "semi" not in normalized and "quarter" not in normalized),
        float("qualif" in normalized),
        float(
            any(
                token in normalized
                for token in ("round", "knockout", "quarter", "semi", "final")
            )
            and "group" not in normalized
        ),
    ]


def _build_game_context(
    game_context: dict[str, Any],
    team_ids: Sequence[str],
) -> TensorizedGameContext:
    season = _as_float(game_context.get("season"))
    stage_features = _stage_feature_map(game_context.get("stage"))
    features = torch.tensor(
        [
            _as_float(game_context.get("is_neutral")),
            season,
            *stage_features,
        ],
        dtype=torch.float32,
    )
    team_lookup = {team_id: index for index, team_id in enumerate(team_ids)}
    return TensorizedGameContext(
        features=features,
        home_team_index=team_lookup.get(game_context.get("home_team_id"), -1),
        away_team_index=team_lookup.get(game_context.get("away_team_id"), -1),
    )


def _build_outcome_summary(outcome_state: dict[str, Any]) -> torch.Tensor:
    result = outcome_state.get("result")
    return torch.tensor(
        [
            _as_float(outcome_state.get("home_score")),
            _as_float(outcome_state.get("away_score")),
            _as_float(outcome_state.get("goal_difference")),
            float(result == "home_win"),
            float(result == "draw"),
            float(result == "away_win"),
            float(len(outcome_state.get("appearances", []))),
            float(len(outcome_state.get("player_match_stats", []))),
            float(len(outcome_state.get("team_match_stats", []))),
        ],
        dtype=torch.float32,
    )


def _build_outcome_team_state(
    game_context: dict[str, Any],
    outcome_state: dict[str, Any],
) -> tuple[tuple[str, ...], torch.Tensor]:
    home_team_id = game_context.get("home_team_id")
    away_team_id = game_context.get("away_team_id")
    team_ids = tuple(team_id for team_id in (home_team_id, away_team_id) if team_id is not None)
    player_stats = outcome_state.get("player_match_stats", [])
    team_stats = outcome_state.get("team_match_stats", [])
    score_lookup = {
        home_team_id: _as_float(outcome_state.get("home_score")),
        away_team_id: _as_float(outcome_state.get("away_score")),
    }
    rows: list[list[float]] = []
    for team_id in team_ids:
        team_player_stats = [row for row in player_stats if row.get("team_id") == team_id]
        team_numeric_stats = [row for row in team_stats if row.get("team_id") == team_id]
        rows.append(
            [
                float(team_id == home_team_id),
                score_lookup.get(team_id, 0.0),
                float(len({row.get("player_id") for row in team_player_stats})),
                sum(_as_float(row.get("minutes")) for row in team_player_stats),
                sum(_as_float(row.get("goals_total")) for row in team_player_stats),
                sum(_as_float(row.get("assists")) for row in team_player_stats),
                sum(_as_float(row.get("cards_yellow")) for row in team_player_stats),
                sum(_as_float(row.get("cards_red")) for row in team_player_stats),
                sum(_as_float(row.get("stat_numeric_value")) for row in team_numeric_stats),
            ]
        )
    return team_ids, torch.tensor(rows or [[0.0] * len(OUTCOME_TEAM_FEATURES)], dtype=torch.float32)[: len(team_ids)]


def _build_outcome_player_state(
    game_context: dict[str, Any],
    outcome_state: dict[str, Any],
) -> tuple[tuple[str, ...], torch.Tensor]:
    home_team_id = game_context.get("home_team_id")
    player_stats = outcome_state.get("player_match_stats", [])
    player_ids = tuple(row.get("player_id") for row in player_stats)
    rows: list[list[float]] = []
    for row in player_stats:
        rows.append(
            [
                float(row.get("team_id") == home_team_id),
                _as_float(row.get("minutes")),
                _as_float(row.get("rating")),
                _as_float(row.get("goals_total")),
                _as_float(row.get("assists")),
                _as_float(row.get("passes_total")),
                _as_float(row.get("tackles_total")),
                _as_float(row.get("duels_won")),
                _as_float(row.get("cards_yellow")),
                _as_float(row.get("cards_red")),
                _as_float(row.get("captain")),
                _as_float(row.get("substitute")),
            ]
        )
    return player_ids, torch.tensor(rows or [[0.0] * len(OUTCOME_PLAYER_FEATURES)], dtype=torch.float32)[: len(player_ids)]


def tensorize_training_sample(sample: TrainingSample) -> TensorizedTrainingSample:
    world_state = sample.world_state
    game_context = sample.game_context
    outcome_state = sample.outcome_state

    world_team_ids, world_team_features = _build_world_team_state(world_state)
    world_player_ids, world_player_features = _build_world_player_state(world_state)
    world = TensorizedState(
        team_ids=world_team_ids,
        player_ids=world_player_ids,
        team_features=world_team_features,
        player_features=world_player_features,
        summary_features=_build_world_summary(world_state),
    )
    game = _build_game_context(game_context, world_team_ids)
    outcome_team_ids, outcome_team_features = _build_outcome_team_state(
        game_context,
        outcome_state,
    )
    outcome_player_ids, outcome_player_features = _build_outcome_player_state(
        game_context,
        outcome_state,
    )
    outcome = TensorizedState(
        team_ids=outcome_team_ids,
        player_ids=outcome_player_ids,
        team_features=outcome_team_features,
        player_features=outcome_player_features,
        summary_features=_build_outcome_summary(outcome_state),
    )
    return TensorizedTrainingSample(
        sample_id=sample.sample_id,
        match_id=sample.match_id,
        world=world,
        game=game,
        outcome=outcome,
    )


def _pad_feature_matrices(matrices: Iterable[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    materialized = list(matrices)
    if not materialized:
        raise ValueError("At least one matrix is required")
    feature_dim = materialized[0].shape[1]
    max_rows = max(matrix.shape[0] for matrix in materialized)
    batch = torch.zeros((len(materialized), max_rows, feature_dim), dtype=torch.float32)
    mask = torch.zeros((len(materialized), max_rows), dtype=torch.bool)
    for index, matrix in enumerate(materialized):
        rows = matrix.shape[0]
        if rows == 0:
            continue
        batch[index, :rows] = matrix
        mask[index, :rows] = True
    return batch, mask


def collate_tensorized_samples(
    samples: Sequence[TensorizedTrainingSample],
) -> TensorizedBatch:
    if not samples:
        raise ValueError("At least one tensorized sample is required")

    world_team_features, world_team_mask = _pad_feature_matrices(
        sample.world.team_features for sample in samples
    )
    world_player_features, world_player_mask = _pad_feature_matrices(
        sample.world.player_features for sample in samples
    )
    outcome_team_features, outcome_team_mask = _pad_feature_matrices(
        sample.outcome.team_features for sample in samples
    )
    outcome_player_features, outcome_player_mask = _pad_feature_matrices(
        sample.outcome.player_features for sample in samples
    )

    return TensorizedBatch(
        sample_ids=[sample.sample_id for sample in samples],
        match_ids=[sample.match_id for sample in samples],
        world_team_features=world_team_features,
        world_team_mask=world_team_mask,
        world_player_features=world_player_features,
        world_player_mask=world_player_mask,
        world_summary_features=torch.stack(
            [sample.world.summary_features for sample in samples]
        ),
        game_features=torch.stack([sample.game.features for sample in samples]),
        home_team_indices=torch.tensor(
            [sample.game.home_team_index for sample in samples],
            dtype=torch.long,
        ),
        away_team_indices=torch.tensor(
            [sample.game.away_team_index for sample in samples],
            dtype=torch.long,
        ),
        outcome_team_features=outcome_team_features,
        outcome_team_mask=outcome_team_mask,
        outcome_player_features=outcome_player_features,
        outcome_player_mask=outcome_player_mask,
        outcome_summary_features=torch.stack(
            [sample.outcome.summary_features for sample in samples]
        ),
    )
