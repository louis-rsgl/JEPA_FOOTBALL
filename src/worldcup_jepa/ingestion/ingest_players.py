from __future__ import annotations

from worldcup_jepa.config.settings import Settings
from worldcup_jepa.db.raw_payloads import register_raw_payload
from worldcup_jepa.db.session import Database
from worldcup_jepa.ingestion.api_football_client import (
    ApiFootballClient,
    RawPayloadRef,
    RawResponseStore,
    build_query_key,
)


def ingest_players_for_team(
    *,
    settings: Settings,
    team_id: str,
    season: str,
    database: Database | None = None,
) -> RawPayloadRef:
    client = ApiFootballClient(
        base_url=settings.api_football_base_url,
        api_key=settings.api_football_key,
        timeout_seconds=settings.request_timeout_seconds,
    )
    store = RawResponseStore(settings.raw_data_dir)
    params = {"team": team_id, "season": season}
    payload = client.request_json("players", params=params)
    ref = store.store(
        resource="players",
        query_key=build_query_key(params),
        payload=payload,
    )
    if database is not None:
        register_raw_payload(database, ref)
    return ref
