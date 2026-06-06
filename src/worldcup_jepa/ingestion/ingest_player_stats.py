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


def ingest_fixture_player_stats(
    *,
    settings: Settings,
    fixture_id: str,
    team_id: str | None = None,
    database: Database | None = None,
) -> RawPayloadRef:
    client = ApiFootballClient(
        base_url=settings.api_football_base_url,
        api_key=settings.api_football_key,
        timeout_seconds=settings.request_timeout_seconds,
    )
    store = RawResponseStore(settings.raw_data_dir)
    params = {"fixture": fixture_id, "team": team_id}
    payload = client.request_json("fixtures/players", params=params)
    ref = store.store(
        resource="player_stats",
        query_key=build_query_key(params),
        payload=payload,
    )
    if database is not None:
        register_raw_payload(database, ref)
    return ref
