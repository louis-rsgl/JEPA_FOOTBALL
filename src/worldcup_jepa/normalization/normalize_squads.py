from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from worldcup_jepa.db.models import DEFAULT_SOURCE_NAME
from worldcup_jepa.utils import json_dumps, slugify, utc_now


@dataclass(slots=True)
class SquadNormalizationBundle:
    teams: list[dict[str, Any]]
    players: list[dict[str, Any]]
    squad_memberships: list[dict[str, Any]]


def _normalize_team(
    team: dict[str, Any],
    *,
    normalized_at: str,
    data_version: int,
) -> dict[str, Any]:
    return {
        "source_id": str(team["id"]),
        "source_name": DEFAULT_SOURCE_NAME,
        "name": team.get("name") or f"team-{team['id']}",
        "country": team.get("country"),
        "is_national_team": int(bool(team.get("national"))),
        "created_at": normalized_at,
        "updated_at": normalized_at,
        "data_version": data_version,
    }


def _normalize_player(
    player: dict[str, Any],
    *,
    normalized_at: str,
    data_version: int,
) -> dict[str, Any]:
    return {
        "source_id": str(player["id"]),
        "source_name": DEFAULT_SOURCE_NAME,
        "name": player.get("name") or f"player-{player['id']}",
        "first_name": player.get("firstname"),
        "last_name": player.get("lastname"),
        "nationality": player.get("nationality"),
        "birth_date": player.get("birth", {}).get("date"),
        "created_at": normalized_at,
        "updated_at": normalized_at,
        "data_version": data_version,
    }


def normalize_squads_bundle(
    payload: dict[str, Any],
    *,
    observed_at: str | None = None,
    normalized_at: str | None = None,
    data_version: int = 1,
) -> SquadNormalizationBundle:
    known_at = observed_at or utc_now().isoformat()
    now = normalized_at or utc_now().isoformat()
    teams: dict[str, dict[str, Any]] = {}
    players: dict[str, dict[str, Any]] = {}
    squad_memberships: list[dict[str, Any]] = []

    for item in payload.get("response", []):
        team = item.get("team", {})
        team_id = team.get("id")
        if team_id is None:
            continue
        team_id_str = str(team_id)
        teams[team_id_str] = _normalize_team(
            team,
            normalized_at=now,
            data_version=data_version,
        )
        for player in item.get("players", []):
            player_id = player.get("id")
            if player_id is None:
                continue
            player_id_str = str(player_id)
            players[player_id_str] = _normalize_player(
                player,
                normalized_at=now,
                data_version=data_version,
            )
            squad_memberships.append(
                {
                    "source_id": ":".join(
                        [
                            "squad",
                            team_id_str,
                            player_id_str,
                            slugify(known_at).lower(),
                        ]
                    ),
                    "source_name": DEFAULT_SOURCE_NAME,
                    "team_id": team_id_str,
                    "player_id": player_id_str,
                    "shirt_number": player.get("number"),
                    "position": player.get("position"),
                    "age": player.get("age"),
                    "observed_at": known_at,
                    "created_at": now,
                    "updated_at": now,
                    "data_version": data_version,
                    "metadata_json": json_dumps(
                        {
                            "photo": player.get("photo"),
                        }
                    ),
                }
            )

    return SquadNormalizationBundle(
        teams=list(teams.values()),
        players=list(players.values()),
        squad_memberships=squad_memberships,
    )
