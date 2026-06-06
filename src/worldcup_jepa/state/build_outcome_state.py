from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping

from worldcup_jepa.db.models import COMPLETED_MATCH_STATUSES
from worldcup_jepa.db.session import Database
from worldcup_jepa.utils import row_to_dict


@dataclass(slots=True)
class OutcomeState:
    match_id: str
    status: str
    home_score: int | None
    away_score: int | None
    result: str | None
    goal_difference: int | None
    appearances: list[dict[str, Any]]
    player_match_stats: list[dict[str, Any]]
    team_match_stats: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def derive_result(home_score: int | None, away_score: int | None) -> str | None:
    if home_score is None or away_score is None:
        return None
    if home_score > away_score:
        return "home_win"
    if away_score > home_score:
        return "away_win"
    return "draw"


def build_outcome_state(
    database: Database,
    match_row: Mapping[str, Any],
) -> OutcomeState:
    match = row_to_dict(match_row)
    if match["status"] not in COMPLETED_MATCH_STATUSES:
        raise ValueError(
            f"Match {match['source_id']} is not complete: {match['status']!r}"
        )

    appearances = [
        row_to_dict(row)
        for row in database.fetch_all(
            """
            SELECT *
            FROM appearances
            WHERE match_id = ?
            ORDER BY observed_at, team_id, player_id
            """,
            (match["source_id"],),
        )
    ]
    player_match_stats = [
        row_to_dict(row)
        for row in database.fetch_all(
            """
            SELECT *
            FROM player_match_stats
            WHERE match_id = ?
            ORDER BY observed_at, team_id, player_id
            """,
            (match["source_id"],),
        )
    ]
    team_match_stats = [
        row_to_dict(row)
        for row in database.fetch_all(
            """
            SELECT *
            FROM team_match_stats
            WHERE match_id = ?
            ORDER BY observed_at, team_id, stat_type
            """,
            (match["source_id"],),
        )
    ]
    home_score = match.get("home_score")
    away_score = match.get("away_score")
    goal_difference = None
    if home_score is not None and away_score is not None:
        goal_difference = home_score - away_score

    return OutcomeState(
        match_id=match["source_id"],
        status=match["status"],
        home_score=home_score,
        away_score=away_score,
        result=derive_result(home_score, away_score),
        goal_difference=goal_difference,
        appearances=appearances,
        player_match_stats=player_match_stats,
        team_match_stats=team_match_stats,
    )
