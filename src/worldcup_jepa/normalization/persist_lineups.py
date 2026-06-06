from __future__ import annotations

from dataclasses import dataclass

from worldcup_jepa.db.raw_payloads import StoredRawPayload, list_raw_payloads
from worldcup_jepa.db.session import Database, upsert_rows
from worldcup_jepa.ingestion.api_football_client import parse_query_key
from worldcup_jepa.normalization.normalize_lineups import normalize_lineup_bundle


@dataclass(slots=True)
class LineupPersistenceSummary:
    raw_payload_count: int = 0
    team_count: int = 0
    player_count: int = 0
    appearance_count: int = 0


def persist_lineups_payload(
    database: Database,
    fixture_id: str,
    payload: dict,
    *,
    observed_at: str,
    normalized_at: str | None = None,
    data_version: int = 1,
) -> LineupPersistenceSummary:
    bundle = normalize_lineup_bundle(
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
            "appearances",
            bundle.appearances,
            conflict_columns=("source_id",),
        )
    return LineupPersistenceSummary(
        raw_payload_count=1,
        team_count=len(bundle.teams),
        player_count=len(bundle.players),
        appearance_count=len(bundle.appearances),
    )


def persist_registered_lineups_payload(
    database: Database,
    payload_ref: StoredRawPayload,
    *,
    normalized_at: str | None = None,
    data_version: int = 1,
) -> LineupPersistenceSummary:
    params = parse_query_key(payload_ref.query_key)
    fixture_id = params.get("fixture")
    if not fixture_id:
        raise ValueError(
            f"Stored lineup payload is missing fixture query param: {payload_ref.query_key!r}"
        )
    return persist_lineups_payload(
        database,
        fixture_id,
        payload_ref.read_json(),
        observed_at=payload_ref.fetched_at,
        normalized_at=normalized_at,
        data_version=data_version,
    )


def persist_all_registered_lineups_payloads(
    database: Database,
    *,
    normalized_at: str | None = None,
    data_version: int = 1,
) -> LineupPersistenceSummary:
    summary = LineupPersistenceSummary()
    for payload_ref in list_raw_payloads(database, resource="lineups"):
        result = persist_registered_lineups_payload(
            database,
            payload_ref,
            normalized_at=normalized_at,
            data_version=data_version,
        )
        summary.raw_payload_count += result.raw_payload_count
        summary.team_count += result.team_count
        summary.player_count += result.player_count
        summary.appearance_count += result.appearance_count
    return summary
