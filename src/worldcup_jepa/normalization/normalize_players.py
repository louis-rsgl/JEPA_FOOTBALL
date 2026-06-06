from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from worldcup_jepa.db.models import DEFAULT_SOURCE_NAME
from worldcup_jepa.utils import utc_now


@dataclass(slots=True)
class PlayerNormalizationBundle:
    players: list[dict[str, Any]]
    teams: list[dict[str, Any]]


def normalize_players_payload(
    payload: dict[str, Any],
    *,
    normalized_at: str | None = None,
    data_version: int = 1,
) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    now = normalized_at or utc_now().isoformat()
    for item in payload.get("response", []):
        player = item.get("player", {})
        birth = player.get("birth", {})
        normalized.append(
            {
                "source_id": str(player["id"]),
                "source_name": DEFAULT_SOURCE_NAME,
                "name": player.get("name"),
                "first_name": player.get("firstname"),
                "last_name": player.get("lastname"),
                "nationality": player.get("nationality"),
                "birth_date": birth.get("date"),
                "created_at": now,
                "updated_at": now,
                "data_version": data_version,
            }
        )
    return normalized


def normalize_teams_from_players_payload(
    payload: dict[str, Any],
    *,
    normalized_at: str | None = None,
    data_version: int = 1,
) -> list[dict[str, Any]]:
    now = normalized_at or utc_now().isoformat()
    teams: dict[str, dict[str, Any]] = {}
    for item in payload.get("response", []):
        for statistics in item.get("statistics", []):
            team = statistics.get("team", {})
            team_id = team.get("id")
            if team_id is None:
                continue
            teams[str(team_id)] = {
                "source_id": str(team_id),
                "source_name": DEFAULT_SOURCE_NAME,
                "name": team.get("name") or f"team-{team_id}",
                "country": team.get("country"),
                "is_national_team": int(bool(team.get("national"))),
                "created_at": now,
                "updated_at": now,
                "data_version": data_version,
            }
    return list(teams.values())


def normalize_player_bundle(
    payload: dict[str, Any],
    *,
    normalized_at: str | None = None,
    data_version: int = 1,
) -> PlayerNormalizationBundle:
    return PlayerNormalizationBundle(
        players=normalize_players_payload(
            payload,
            normalized_at=normalized_at,
            data_version=data_version,
        ),
        teams=normalize_teams_from_players_payload(
            payload,
            normalized_at=normalized_at,
            data_version=data_version,
        ),
    )
