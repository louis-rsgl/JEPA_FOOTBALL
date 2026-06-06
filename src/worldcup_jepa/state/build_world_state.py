from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Sequence

from worldcup_jepa.db.session import Database
from worldcup_jepa.state.temporal_cutoff import assert_no_future_records
from worldcup_jepa.utils import row_to_dict


@dataclass(slots=True)
class WorldState:
    cutoff_at: str
    matches: list[dict[str, Any]]
    appearances: list[dict[str, Any]]
    availability_records: list[dict[str, Any]]
    squad_memberships: list[dict[str, Any]]
    player_match_stats: list[dict[str, Any]]
    team_match_stats: list[dict[str, Any]]
    standings: list[dict[str, Any]]
    team_ids: list[str]
    player_ids: list[str]
    summary: dict[str, int]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_world_state(
    database: Database,
    cutoff_at: str,
    *,
    focus_team_ids: Sequence[str] | None = None,
) -> WorldState:
    params: list[str] = [cutoff_at, cutoff_at]
    match_sql = """
        SELECT *
        FROM matches
        WHERE observed_at < ?
          AND kickoff_at < ?
    """
    if focus_team_ids:
        placeholders = ",".join("?" for _ in focus_team_ids)
        match_sql += f"""
          AND (
            home_team_id IN ({placeholders})
            OR away_team_id IN ({placeholders})
          )
        """
        params.extend(focus_team_ids)
        params.extend(focus_team_ids)
    match_sql += " ORDER BY kickoff_at, source_id"
    matches = [row_to_dict(row) for row in database.fetch_all(match_sql, params)]

    appearances = [
        row_to_dict(row)
        for row in database.fetch_all(
            """
            SELECT *
            FROM appearances
            WHERE observed_at < ?
            ORDER BY observed_at, team_id, player_id
            """,
            (cutoff_at,),
        )
    ]
    if focus_team_ids:
        allowed = set(focus_team_ids)
        appearances = [row for row in appearances if row["team_id"] in allowed]

    availability_records = [
        row_to_dict(row)
        for row in database.fetch_all(
            """
            SELECT *
            FROM availability_records
            WHERE observed_at < ?
            ORDER BY observed_at, player_id
            """,
            (cutoff_at,),
        )
    ]
    if focus_team_ids:
        allowed = set(focus_team_ids)
        availability_records = [
            row
            for row in availability_records
            if row.get("team_id") is None or row["team_id"] in allowed
        ]

    squad_memberships = [
        row_to_dict(row)
        for row in database.fetch_all(
            """
            SELECT *
            FROM squad_memberships
            WHERE observed_at < ?
            ORDER BY observed_at, team_id, player_id
            """,
            (cutoff_at,),
        )
    ]
    if focus_team_ids:
        allowed = set(focus_team_ids)
        squad_memberships = [row for row in squad_memberships if row["team_id"] in allowed]

    player_match_stats = [
        row_to_dict(row)
        for row in database.fetch_all(
            """
            SELECT *
            FROM player_match_stats
            WHERE observed_at < ?
            ORDER BY observed_at, match_id, team_id, player_id
            """,
            (cutoff_at,),
        )
    ]
    if focus_team_ids:
        allowed = set(focus_team_ids)
        player_match_stats = [row for row in player_match_stats if row["team_id"] in allowed]

    team_match_stats = [
        row_to_dict(row)
        for row in database.fetch_all(
            """
            SELECT *
            FROM team_match_stats
            WHERE observed_at < ?
            ORDER BY observed_at, match_id, team_id, stat_type
            """,
            (cutoff_at,),
        )
    ]
    if focus_team_ids:
        allowed = set(focus_team_ids)
        team_match_stats = [row for row in team_match_stats if row["team_id"] in allowed]

    standings = [
        row_to_dict(row)
        for row in database.fetch_all(
            """
            SELECT *
            FROM standings
            WHERE observed_at < ?
            ORDER BY observed_at, competition_id, group_name, rank, team_id
            """,
            (cutoff_at,),
        )
    ]
    if focus_team_ids:
        allowed = set(focus_team_ids)
        standings = [row for row in standings if row["team_id"] in allowed]

    assert_no_future_records(matches, cutoff_at)
    assert_no_future_records(appearances, cutoff_at)
    assert_no_future_records(availability_records, cutoff_at)
    assert_no_future_records(squad_memberships, cutoff_at)
    assert_no_future_records(player_match_stats, cutoff_at)
    assert_no_future_records(team_match_stats, cutoff_at)
    assert_no_future_records(standings, cutoff_at)

    team_ids = sorted(
        {
            team_id
            for row in matches
            for team_id in (row["home_team_id"], row["away_team_id"])
        }
        | {row["team_id"] for row in appearances}
        | {row["team_id"] for row in squad_memberships}
        | {row["team_id"] for row in player_match_stats}
        | {row["team_id"] for row in team_match_stats}
        | {row["team_id"] for row in standings}
        | {
            row["team_id"]
            for row in availability_records
            if row.get("team_id") is not None
        }
    )
    player_ids = sorted(
        {row["player_id"] for row in appearances}
        | {row["player_id"] for row in availability_records}
        | {row["player_id"] for row in squad_memberships}
        | {row["player_id"] for row in player_match_stats}
    )

    return WorldState(
        cutoff_at=cutoff_at,
        matches=matches,
        appearances=appearances,
        availability_records=availability_records,
        squad_memberships=squad_memberships,
        player_match_stats=player_match_stats,
        team_match_stats=team_match_stats,
        standings=standings,
        team_ids=team_ids,
        player_ids=player_ids,
        summary={
            "match_count": len(matches),
            "appearance_count": len(appearances),
            "availability_count": len(availability_records),
            "squad_membership_count": len(squad_memberships),
            "player_match_stat_count": len(player_match_stats),
            "team_match_stat_count": len(team_match_stats),
            "standings_count": len(standings),
            "team_count": len(team_ids),
            "player_count": len(player_ids),
        },
    )
