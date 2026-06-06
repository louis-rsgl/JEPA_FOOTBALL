from __future__ import annotations

from dataclasses import dataclass

from worldcup_jepa.db.raw_payloads import StoredRawPayload, list_raw_payloads
from worldcup_jepa.db.session import Database, upsert_rows
from worldcup_jepa.normalization.normalize_injuries import normalize_injuries_bundle


@dataclass(slots=True)
class InjuryPersistenceSummary:
    raw_payload_count: int = 0
    team_count: int = 0
    player_count: int = 0
    availability_count: int = 0


def persist_injuries_payload(
    database: Database,
    payload: dict,
    *,
    observed_at: str,
    normalized_at: str | None = None,
    data_version: int = 1,
) -> InjuryPersistenceSummary:
    bundle = normalize_injuries_bundle(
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
            "availability_records",
            bundle.availability_records,
            conflict_columns=("source_id",),
        )
    return InjuryPersistenceSummary(
        raw_payload_count=1,
        team_count=len(bundle.teams),
        player_count=len(bundle.players),
        availability_count=len(bundle.availability_records),
    )


def persist_registered_injuries_payload(
    database: Database,
    payload_ref: StoredRawPayload,
    *,
    normalized_at: str | None = None,
    data_version: int = 1,
) -> InjuryPersistenceSummary:
    return persist_injuries_payload(
        database,
        payload_ref.read_json(),
        observed_at=payload_ref.fetched_at,
        normalized_at=normalized_at,
        data_version=data_version,
    )


def persist_all_registered_injuries_payloads(
    database: Database,
    *,
    normalized_at: str | None = None,
    data_version: int = 1,
) -> InjuryPersistenceSummary:
    summary = InjuryPersistenceSummary()
    for payload_ref in list_raw_payloads(database, resource="injuries"):
        result = persist_registered_injuries_payload(
            database,
            payload_ref,
            normalized_at=normalized_at,
            data_version=data_version,
        )
        summary.raw_payload_count += result.raw_payload_count
        summary.team_count += result.team_count
        summary.player_count += result.player_count
        summary.availability_count += result.availability_count
    return summary
