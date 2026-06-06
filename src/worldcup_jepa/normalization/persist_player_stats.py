from __future__ import annotations

from dataclasses import dataclass

from worldcup_jepa.db.raw_payloads import StoredRawPayload, list_raw_payloads
from worldcup_jepa.db.session import Database, upsert_rows
from worldcup_jepa.ingestion.api_football_client import parse_query_key
from worldcup_jepa.normalization.normalize_player_stats import (
    normalize_player_stats_bundle,
)


@dataclass(slots=True)
class PlayerStatsPersistenceSummary:
    raw_payload_count: int = 0
    team_count: int = 0
    player_count: int = 0
    player_match_stat_count: int = 0


def persist_player_stats_payload(
    database: Database,
    fixture_id: str,
    payload: dict,
    *,
    observed_at: str,
    normalized_at: str | None = None,
    data_version: int = 1,
) -> PlayerStatsPersistenceSummary:
    bundle = normalize_player_stats_bundle(
        fixture_id,
        payload,
        observed_at=observed_at,
        normalized_at=normalized_at,
        data_version=data_version,
    )
    with database.session() as connection:
        upsert_rows(
            connection,
            "teams",
            bundle.teams,
            conflict_columns=("source_id",),
        )
        upsert_rows(
            connection,
            "players",
            bundle.players,
            conflict_columns=("source_id",),
        )
        upsert_rows(
            connection,
            "player_match_stats",
            bundle.player_match_stats,
            conflict_columns=("source_id",),
        )
    return PlayerStatsPersistenceSummary(
        raw_payload_count=1,
        team_count=len(bundle.teams),
        player_count=len(bundle.players),
        player_match_stat_count=len(bundle.player_match_stats),
    )


def persist_registered_player_stats_payload(
    database: Database,
    payload_ref: StoredRawPayload,
    *,
    normalized_at: str | None = None,
    data_version: int = 1,
) -> PlayerStatsPersistenceSummary:
    params = parse_query_key(payload_ref.query_key)
    fixture_id = params.get("fixture")
    if not fixture_id:
        raise ValueError(
            f"Stored player stats payload is missing fixture query param: {payload_ref.query_key!r}"
        )
    return persist_player_stats_payload(
        database,
        fixture_id,
        payload_ref.read_json(),
        observed_at=payload_ref.fetched_at,
        normalized_at=normalized_at,
        data_version=data_version,
    )


def persist_all_registered_player_stats_payloads(
    database: Database,
    *,
    normalized_at: str | None = None,
    data_version: int = 1,
) -> PlayerStatsPersistenceSummary:
    summary = PlayerStatsPersistenceSummary()
    for payload_ref in list_raw_payloads(database, resource="player_stats"):
        result = persist_registered_player_stats_payload(
            database,
            payload_ref,
            normalized_at=normalized_at,
            data_version=data_version,
        )
        summary.raw_payload_count += result.raw_payload_count
        summary.team_count += result.team_count
        summary.player_count += result.player_count
        summary.player_match_stat_count += result.player_match_stat_count
    return summary
