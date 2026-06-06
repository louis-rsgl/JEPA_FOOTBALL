from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from worldcup_jepa.db.models import DEFAULT_SOURCE_NAME
from worldcup_jepa.utils import json_dumps, slugify, utc_now


@dataclass(slots=True)
class InjuryNormalizationBundle:
    players: list[dict[str, Any]]
    teams: list[dict[str, Any]]
    availability_records: list[dict[str, Any]]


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
        "birth_date": None,
        "created_at": normalized_at,
        "updated_at": normalized_at,
        "data_version": data_version,
    }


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


def normalize_injuries_bundle(
    payload: dict[str, Any],
    *,
    observed_at: str | None = None,
    normalized_at: str | None = None,
    data_version: int = 1,
) -> InjuryNormalizationBundle:
    known_at = observed_at or utc_now().isoformat()
    now = normalized_at or utc_now().isoformat()
    players: dict[str, dict[str, Any]] = {}
    teams: dict[str, dict[str, Any]] = {}
    availability_records: list[dict[str, Any]] = []

    for item in payload.get("response", []):
        player = item.get("player", {})
        player_id = player.get("id")
        if player_id is None:
            continue
        player_id_str = str(player_id)
        players[player_id_str] = _normalize_player(
            player,
            normalized_at=now,
            data_version=data_version,
        )

        team = item.get("team", {})
        team_id = team.get("id")
        team_id_str = str(team_id) if team_id is not None else None
        if team_id is not None:
            teams[team_id_str] = _normalize_team(
                team,
                normalized_at=now,
                data_version=data_version,
            )

        fixture = item.get("fixture", {})
        fixture_id = fixture.get("id")
        availability_type = (
            player.get("type")
            or item.get("type")
            or item.get("status")
            or "unavailable"
        )
        reason = player.get("reason") or item.get("reason") or "unknown"
        source_id = ":".join(
            [
                "availability",
                player_id_str,
                team_id_str or "no-team",
                str(fixture_id) if fixture_id is not None else "no-fixture",
                slugify(str(availability_type)).lower(),
                slugify(str(reason)).lower(),
                slugify(known_at).lower(),
            ]
        )
        availability_records.append(
            {
                "source_id": source_id,
                "source_name": DEFAULT_SOURCE_NAME,
                "player_id": player_id_str,
                "team_id": team_id_str,
                "status": slugify(str(availability_type)).lower() or "unavailable",
                "start_at": fixture.get("date") or item.get("date"),
                "end_at": None,
                "observed_at": known_at,
                "created_at": now,
                "updated_at": now,
                "data_version": data_version,
                "metadata_json": json_dumps(
                    {
                        "reason": reason,
                        "fixture_id": fixture_id,
                        "fixture_date": fixture.get("date"),
                        "league": item.get("league"),
                        "player_type": player.get("type"),
                    }
                ),
            }
        )

    return InjuryNormalizationBundle(
        players=list(players.values()),
        teams=list(teams.values()),
        availability_records=availability_records,
    )
