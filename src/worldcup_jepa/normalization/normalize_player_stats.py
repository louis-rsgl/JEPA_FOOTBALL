from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from worldcup_jepa.db.models import DEFAULT_SOURCE_NAME
from worldcup_jepa.utils import json_dumps, utc_now


@dataclass(slots=True)
class PlayerStatsNormalizationBundle:
    teams: list[dict[str, Any]]
    players: list[dict[str, Any]]
    player_match_stats: list[dict[str, Any]]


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
        "birth_date": None,
        "created_at": normalized_at,
        "updated_at": normalized_at,
        "data_version": data_version,
    }


def _as_int(value: Any) -> int | None:
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)
    try:
        return int(str(value).strip())
    except ValueError:
        return None


def _as_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    if isinstance(value, (int, float)):
        return float(value)
    try:
        return float(str(value).strip())
    except ValueError:
        return None


def normalize_player_stats_bundle(
    fixture_id: str,
    payload: dict[str, Any],
    *,
    observed_at: str | None = None,
    normalized_at: str | None = None,
    data_version: int = 1,
) -> PlayerStatsNormalizationBundle:
    known_at = observed_at or utc_now().isoformat()
    now = normalized_at or utc_now().isoformat()
    teams: dict[str, dict[str, Any]] = {}
    players: dict[str, dict[str, Any]] = {}
    player_match_stats: list[dict[str, Any]] = []

    for team_entry in payload.get("response", []):
        team = team_entry.get("team", {})
        team_id = team.get("id")
        if team_id is None:
            continue
        team_id_str = str(team_id)
        teams[team_id_str] = _normalize_team(
            team,
            normalized_at=now,
            data_version=data_version,
        )
        for player_entry in team_entry.get("players", []):
            player = player_entry.get("player", {})
            player_id = player.get("id")
            if player_id is None:
                continue
            player_id_str = str(player_id)
            players[player_id_str] = _normalize_player(
                player,
                normalized_at=now,
                data_version=data_version,
            )
            stats = {}
            if player_entry.get("statistics"):
                stats = player_entry["statistics"][0]
            games = stats.get("games", {})
            shots = stats.get("shots", {})
            goals = stats.get("goals", {})
            passes = stats.get("passes", {})
            tackles = stats.get("tackles", {})
            duels = stats.get("duels", {})
            dribbles = stats.get("dribbles", {})
            fouls = stats.get("fouls", {})
            cards = stats.get("cards", {})
            penalty = stats.get("penalty", {})

            player_match_stats.append(
                {
                    "source_id": f"{fixture_id}:{team_id_str}:{player_id_str}",
                    "source_name": DEFAULT_SOURCE_NAME,
                    "match_id": fixture_id,
                    "team_id": team_id_str,
                    "player_id": player_id_str,
                    "minutes": _as_int(games.get("minutes")),
                    "shirt_number": _as_int(games.get("number")),
                    "position": games.get("position"),
                    "rating": _as_float(games.get("rating")),
                    "captain": _as_int(games.get("captain")),
                    "substitute": _as_int(games.get("substitute")),
                    "offsides": _as_int(stats.get("offsides")),
                    "shots_total": _as_int(shots.get("total")),
                    "shots_on": _as_int(shots.get("on")),
                    "goals_total": _as_int(goals.get("total")),
                    "goals_conceded": _as_int(goals.get("conceded")),
                    "assists": _as_int(goals.get("assists")),
                    "saves": _as_int(goals.get("saves")),
                    "passes_total": _as_int(passes.get("total")),
                    "passes_key": _as_int(passes.get("key")),
                    "passes_accuracy": _as_int(passes.get("accuracy")),
                    "tackles_total": _as_int(tackles.get("total")),
                    "tackles_blocks": _as_int(tackles.get("blocks")),
                    "tackles_interceptions": _as_int(tackles.get("interceptions")),
                    "duels_total": _as_int(duels.get("total")),
                    "duels_won": _as_int(duels.get("won")),
                    "dribbles_attempts": _as_int(dribbles.get("attempts")),
                    "dribbles_success": _as_int(dribbles.get("success")),
                    "fouls_drawn": _as_int(fouls.get("drawn")),
                    "fouls_committed": _as_int(fouls.get("committed")),
                    "cards_yellow": _as_int(cards.get("yellow")),
                    "cards_red": _as_int(cards.get("red")),
                    "penalty_won": _as_int(penalty.get("won")),
                    "penalty_committed": _as_int(
                        penalty.get("committed", penalty.get("commited"))
                    ),
                    "penalty_scored": _as_int(penalty.get("scored")),
                    "penalty_missed": _as_int(penalty.get("missed")),
                    "penalty_saved": _as_int(penalty.get("saved")),
                    "observed_at": known_at,
                    "created_at": now,
                    "updated_at": now,
                    "data_version": data_version,
                    "metadata_json": json_dumps({"raw_statistics": stats}),
                }
            )

    return PlayerStatsNormalizationBundle(
        teams=list(teams.values()),
        players=list(players.values()),
        player_match_stats=player_match_stats,
    )
