from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping

from worldcup_jepa.utils import row_to_dict


@dataclass(slots=True)
class GameContext:
    match_id: str
    kickoff_at: str
    competition_id: str | None
    season: str | None
    stage: str | None
    venue_id: str | None
    home_team_id: str
    away_team_id: str
    is_neutral: bool
    status: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_game_context(match_row: Mapping[str, Any]) -> GameContext:
    match = row_to_dict(match_row)
    return GameContext(
        match_id=match["source_id"],
        kickoff_at=match["kickoff_at"],
        competition_id=match.get("competition_id"),
        season=match.get("season"),
        stage=match.get("stage"),
        venue_id=match.get("venue_id"),
        home_team_id=match["home_team_id"],
        away_team_id=match["away_team_id"],
        is_neutral=bool(match.get("is_neutral", 0)),
        status=match["status"],
    )
