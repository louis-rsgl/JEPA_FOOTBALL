from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from worldcup_jepa.db.models import DEFAULT_SOURCE_NAME
from worldcup_jepa.utils import json_dumps, slugify, utc_now


@dataclass(slots=True)
class StandingsNormalizationBundle:
    competitions: list[dict[str, Any]]
    teams: list[dict[str, Any]]
    standings: list[dict[str, Any]]


def normalize_standings_bundle(
    payload: dict[str, Any],
    *,
    observed_at: str | None = None,
    normalized_at: str | None = None,
    data_version: int = 1,
) -> StandingsNormalizationBundle:
    known_at = observed_at or utc_now().isoformat()
    now = normalized_at or utc_now().isoformat()
    competitions: dict[str, dict[str, Any]] = {}
    teams: dict[str, dict[str, Any]] = {}
    standings_rows: list[dict[str, Any]] = []

    for response in payload.get("response", []):
        league = response.get("league", {})
        competition_id = league.get("id")
        if competition_id is None:
            continue
        competition_id_str = str(competition_id)
        competitions[competition_id_str] = {
            "source_id": competition_id_str,
            "source_name": DEFAULT_SOURCE_NAME,
            "name": league.get("name") or f"competition-{competition_id_str}",
            "country": league.get("country"),
            "season": str(league["season"]) if league.get("season") is not None else None,
            "created_at": now,
            "updated_at": now,
            "data_version": data_version,
        }

        for standing_group in league.get("standings", []):
            for entry in standing_group:
                team = entry.get("team", {})
                team_id = team.get("id")
                if team_id is None:
                    continue
                team_id_str = str(team_id)
                teams[team_id_str] = {
                    "source_id": team_id_str,
                    "source_name": DEFAULT_SOURCE_NAME,
                    "name": team.get("name") or f"team-{team_id_str}",
                    "country": team.get("country"),
                    "is_national_team": int(bool(team.get("national"))),
                    "created_at": now,
                    "updated_at": now,
                    "data_version": data_version,
                }
                group_name = entry.get("group")
                group_key = slugify((group_name or "overall")).lower()
                observed_key = slugify(known_at).lower()
                source_id = (
                    f"{competition_id_str}:"
                    f"{league.get('season')}:"
                    f"{group_key}:"
                    f"{team_id_str}:"
                    f"{observed_key}"
                )
                all_record = entry.get("all", {})
                standings_rows.append(
                    {
                        "source_id": source_id,
                        "source_name": DEFAULT_SOURCE_NAME,
                        "competition_id": competition_id_str,
                        "season": str(league["season"])
                        if league.get("season") is not None
                        else None,
                        "team_id": team_id_str,
                        "group_name": group_name,
                        "rank": entry.get("rank"),
                        "points": entry.get("points"),
                        "goals_diff": entry.get("goalsDiff"),
                        "form": entry.get("form"),
                        "standing_status": entry.get("status"),
                        "description": entry.get("description"),
                        "played": all_record.get("played"),
                        "wins": all_record.get("win"),
                        "draws": all_record.get("draw"),
                        "losses": all_record.get("lose"),
                        "goals_for": all_record.get("goals", {}).get("for"),
                        "goals_against": all_record.get("goals", {}).get("against"),
                        "observed_at": known_at,
                        "created_at": now,
                        "updated_at": now,
                        "data_version": data_version,
                        "metadata_json": json_dumps(
                            {
                                "home": entry.get("home"),
                                "away": entry.get("away"),
                                "raw_rank": entry.get("rank"),
                            }
                        ),
                    }
                )

    return StandingsNormalizationBundle(
        competitions=list(competitions.values()),
        teams=list(teams.values()),
        standings=standings_rows,
    )
