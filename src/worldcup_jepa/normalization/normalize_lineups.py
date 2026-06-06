from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from worldcup_jepa.db.models import DEFAULT_SOURCE_NAME
from worldcup_jepa.utils import json_dumps, utc_now


@dataclass(slots=True)
class LineupNormalizationBundle:
    teams: list[dict[str, Any]]
    players: list[dict[str, Any]]
    appearances: list[dict[str, Any]]


def _normalize_player_entry(
    *,
    fixture_id: str,
    team_id: str,
    player_wrapper: dict[str, Any],
    started: bool,
    observed_at: str,
    created_at: str,
    data_version: int,
) -> dict[str, Any]:
    player = player_wrapper.get("player", {})
    return {
        "source_id": f"{fixture_id}:{team_id}:{player.get('id')}",
        "source_name": DEFAULT_SOURCE_NAME,
        "match_id": fixture_id,
        "player_id": str(player["id"]),
        "team_id": team_id,
        "started": int(started),
        "minutes": None,
        "position": player.get("pos"),
        "shirt_number": player.get("number"),
        "observed_at": observed_at,
        "created_at": created_at,
        "updated_at": created_at,
        "data_version": data_version,
        "metadata_json": json_dumps({"grid": player.get("grid")}),
    }


def _normalize_minimal_player(
    player_wrapper: dict[str, Any],
    *,
    created_at: str,
    data_version: int,
) -> dict[str, Any]:
    player = player_wrapper.get("player", {})
    return {
        "source_id": str(player["id"]),
        "source_name": DEFAULT_SOURCE_NAME,
        "name": player.get("name") or f"player-{player['id']}",
        "first_name": None,
        "last_name": None,
        "nationality": None,
        "birth_date": None,
        "created_at": created_at,
        "updated_at": created_at,
        "data_version": data_version,
    }


def _normalize_team(
    team: dict[str, Any],
    *,
    created_at: str,
    data_version: int,
) -> dict[str, Any]:
    return {
        "source_id": str(team["id"]),
        "source_name": DEFAULT_SOURCE_NAME,
        "name": team.get("name") or f"team-{team['id']}",
        "country": team.get("country"),
        "is_national_team": int(bool(team.get("national"))),
        "created_at": created_at,
        "updated_at": created_at,
        "data_version": data_version,
    }


def normalize_lineups_payload(
    fixture_id: str,
    payload: dict[str, Any],
    *,
    observed_at: str | None = None,
    normalized_at: str | None = None,
    data_version: int = 1,
) -> list[dict[str, Any]]:
    return normalize_lineup_bundle(
        fixture_id,
        payload,
        observed_at=observed_at,
        normalized_at=normalized_at,
        data_version=data_version,
    ).appearances


def normalize_lineup_bundle(
    fixture_id: str,
    payload: dict[str, Any],
    *,
    observed_at: str | None = None,
    normalized_at: str | None = None,
    data_version: int = 1,
) -> LineupNormalizationBundle:
    records: list[dict[str, Any]] = []
    known_at = observed_at or utc_now().isoformat()
    created_at = normalized_at or utc_now().isoformat()
    teams: dict[str, dict[str, Any]] = {}
    players: dict[str, dict[str, Any]] = {}

    for lineup in payload.get("response", []):
        team = lineup.get("team", {})
        if team.get("id") is None:
            continue
        team_id = str(team["id"])
        teams[team_id] = _normalize_team(
            team,
            created_at=created_at,
            data_version=data_version,
        )
        seen_for_team: set[str] = set()
        for entry in lineup.get("startXI", []):
            row = _normalize_player_entry(
                fixture_id=fixture_id,
                team_id=team_id,
                player_wrapper=entry,
                started=True,
                observed_at=known_at,
                created_at=created_at,
                data_version=data_version,
            )
            seen_for_team.add(row["player_id"])
            players[row["player_id"]] = _normalize_minimal_player(
                entry,
                created_at=created_at,
                data_version=data_version,
            )
            records.append(row)

        for entry in lineup.get("substitutes", []):
            player_id = str(entry.get("player", {}).get("id"))
            if player_id in seen_for_team:
                continue
            players[player_id] = _normalize_minimal_player(
                entry,
                created_at=created_at,
                data_version=data_version,
            )
            records.append(
                _normalize_player_entry(
                    fixture_id=fixture_id,
                    team_id=team_id,
                    player_wrapper=entry,
                    started=False,
                    observed_at=known_at,
                    created_at=created_at,
                    data_version=data_version,
                )
            )
    return LineupNormalizationBundle(
        teams=list(teams.values()),
        players=list(players.values()),
        appearances=records,
    )
