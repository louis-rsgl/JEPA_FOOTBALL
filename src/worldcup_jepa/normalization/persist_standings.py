from __future__ import annotations

from dataclasses import dataclass

from worldcup_jepa.db.raw_payloads import StoredRawPayload, list_raw_payloads
from worldcup_jepa.db.session import Database, upsert_rows
from worldcup_jepa.normalization.normalize_standings import normalize_standings_bundle


@dataclass(slots=True)
class StandingsPersistenceSummary:
    raw_payload_count: int = 0
    competition_count: int = 0
    team_count: int = 0
    standings_count: int = 0


def persist_standings_payload(
    database: Database,
    payload: dict,
    *,
    observed_at: str,
    normalized_at: str | None = None,
    data_version: int = 1,
) -> StandingsPersistenceSummary:
    bundle = normalize_standings_bundle(
        payload,
        observed_at=observed_at,
        normalized_at=normalized_at,
        data_version=data_version,
    )
    with database.session() as connection:
        upsert_rows(
            connection,
            "competitions",
            bundle.competitions,
            conflict_columns=("source_id",),
        )
        upsert_rows(
            connection,
            "teams",
            bundle.teams,
            conflict_columns=("source_id",),
        )
        upsert_rows(
            connection,
            "standings",
            bundle.standings,
            conflict_columns=("source_id",),
        )
    return StandingsPersistenceSummary(
        raw_payload_count=1,
        competition_count=len(bundle.competitions),
        team_count=len(bundle.teams),
        standings_count=len(bundle.standings),
    )


def persist_registered_standings_payload(
    database: Database,
    payload_ref: StoredRawPayload,
    *,
    normalized_at: str | None = None,
    data_version: int = 1,
) -> StandingsPersistenceSummary:
    return persist_standings_payload(
        database,
        payload_ref.read_json(),
        observed_at=payload_ref.fetched_at,
        normalized_at=normalized_at,
        data_version=data_version,
    )


def persist_all_registered_standings_payloads(
    database: Database,
    *,
    normalized_at: str | None = None,
    data_version: int = 1,
) -> StandingsPersistenceSummary:
    summary = StandingsPersistenceSummary()
    for payload_ref in list_raw_payloads(database, resource="standings"):
        result = persist_registered_standings_payload(
            database,
            payload_ref,
            normalized_at=normalized_at,
            data_version=data_version,
        )
        summary.raw_payload_count += result.raw_payload_count
        summary.competition_count += result.competition_count
        summary.team_count += result.team_count
        summary.standings_count += result.standings_count
    return summary
