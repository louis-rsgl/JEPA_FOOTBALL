from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from worldcup_jepa.db.models import DEFAULT_SOURCE_NAME
from worldcup_jepa.utils import utc_now


STATUS_MAP = {
    "NS": "scheduled",
    "TBD": "scheduled",
    "PST": "postponed",
    "CANC": "cancelled",
    "ABD": "abandoned",
    "1H": "in_progress",
    "2H": "in_progress",
    "HT": "in_progress",
    "ET": "in_progress",
    "P": "in_progress",
    "FT": "completed",
    "AET": "after_extra_time",
    "PEN": "after_penalties",
}


def normalize_fixture_status(short_status: str | None) -> str:
    if short_status is None:
        return "unknown"
    return STATUS_MAP.get(short_status, short_status.lower())


def normalize_fixture_payload(
    payload: dict[str, Any],
    *,
    observed_at: str | None = None,
    normalized_at: str | None = None,
    data_version: int = 1,
) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    recorded_at = observed_at or utc_now().isoformat()
    now = normalized_at or utc_now().isoformat()

    for item in payload.get("response", []):
        fixture = item.get("fixture", {})
        league = item.get("league", {})
        teams = item.get("teams", {})
        goals = item.get("goals", {})
        home = teams.get("home", {})
        away = teams.get("away", {})
        normalized.append(
            {
                "source_id": str(fixture["id"]),
                "source_name": DEFAULT_SOURCE_NAME,
                "competition_id": str(league["id"]) if league.get("id") is not None else None,
                "season": str(league["season"]) if league.get("season") is not None else None,
                "kickoff_at": fixture.get("date"),
                "observed_at": recorded_at,
                "status": normalize_fixture_status(
                    fixture.get("status", {}).get("short")
                ),
                "stage": league.get("round"),
                "venue_id": str(fixture.get("venue", {}).get("id"))
                if fixture.get("venue", {}).get("id") is not None
                else None,
                "home_team_id": str(home["id"]) if home.get("id") is not None else None,
                "away_team_id": str(away["id"]) if away.get("id") is not None else None,
                "home_score": goals.get("home"),
                "away_score": goals.get("away"),
                "is_neutral": 0,
                "created_at": now,
                "updated_at": now,
                "data_version": data_version,
            }
        )
    return normalized


@dataclass(slots=True)
class FixtureNormalizationBundle:
    competitions: list[dict[str, Any]]
    teams: list[dict[str, Any]]
    matches: list[dict[str, Any]]


def normalize_competitions_from_fixture_payload(
    payload: dict[str, Any],
    *,
    normalized_at: str | None = None,
    data_version: int = 1,
) -> list[dict[str, Any]]:
    now = normalized_at or utc_now().isoformat()
    competitions: dict[str, dict[str, Any]] = {}
    for item in payload.get("response", []):
        league = item.get("league", {})
        league_id = league.get("id")
        if league_id is None:
            continue
        competitions[str(league_id)] = {
            "source_id": str(league_id),
            "source_name": DEFAULT_SOURCE_NAME,
            "name": league.get("name") or f"competition-{league_id}",
            "country": league.get("country"),
            "season": str(league["season"]) if league.get("season") is not None else None,
            "created_at": now,
            "updated_at": now,
            "data_version": data_version,
        }
    return list(competitions.values())


def normalize_teams_from_fixture_payload(
    payload: dict[str, Any],
    *,
    normalized_at: str | None = None,
    data_version: int = 1,
) -> list[dict[str, Any]]:
    now = normalized_at or utc_now().isoformat()
    teams: dict[str, dict[str, Any]] = {}
    for item in payload.get("response", []):
        for side in ("home", "away"):
            team = item.get("teams", {}).get(side, {})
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


def normalize_fixture_bundle(
    payload: dict[str, Any],
    *,
    observed_at: str | None = None,
    normalized_at: str | None = None,
    data_version: int = 1,
) -> FixtureNormalizationBundle:
    return FixtureNormalizationBundle(
        competitions=normalize_competitions_from_fixture_payload(
            payload,
            normalized_at=normalized_at,
            data_version=data_version,
        ),
        teams=normalize_teams_from_fixture_payload(
            payload,
            normalized_at=normalized_at,
            data_version=data_version,
        ),
        matches=normalize_fixture_payload(
            payload,
            observed_at=observed_at,
            normalized_at=normalized_at,
            data_version=data_version,
        ),
    )
