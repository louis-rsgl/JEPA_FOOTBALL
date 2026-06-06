from __future__ import annotations

from dataclasses import dataclass

from worldcup_jepa.db.raw_payloads import StoredRawPayload, list_raw_payloads
from worldcup_jepa.db.session import Database, upsert_rows
from worldcup_jepa.normalization.normalize_players import normalize_player_bundle


@dataclass(slots=True)
class PlayerPersistenceSummary:
    raw_payload_count: int = 0
    team_count: int = 0
    player_count: int = 0


def persist_players_payload(
    database: Database,
    payload: dict,
    *,
    normalized_at: str | None = None,
    data_version: int = 1,
) -> PlayerPersistenceSummary:
    bundle = normalize_player_bundle(
        payload,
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
    return PlayerPersistenceSummary(
        raw_payload_count=1,
        team_count=len(bundle.teams),
        player_count=len(bundle.players),
    )


def persist_registered_players_payload(
    database: Database,
    payload_ref: StoredRawPayload,
    *,
    normalized_at: str | None = None,
    data_version: int = 1,
) -> PlayerPersistenceSummary:
    return persist_players_payload(
        database,
        payload_ref.read_json(),
        normalized_at=normalized_at,
        data_version=data_version,
    )


def persist_all_registered_players_payloads(
    database: Database,
    *,
    normalized_at: str | None = None,
    data_version: int = 1,
) -> PlayerPersistenceSummary:
    summary = PlayerPersistenceSummary()
    for payload_ref in list_raw_payloads(database, resource="players"):
        result = persist_registered_players_payload(
            database,
            payload_ref,
            normalized_at=normalized_at,
            data_version=data_version,
        )
        summary.raw_payload_count += result.raw_payload_count
        summary.team_count += result.team_count
        summary.player_count += result.player_count
    return summary
