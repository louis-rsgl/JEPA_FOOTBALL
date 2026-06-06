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


def ingest_injuries(
    *,
    settings: Settings,
    fixture_id: str | None = None,
    league: str | None = None,
    season: str | None = None,
    team_id: str | None = None,
    player_id: str | None = None,
    date: str | None = None,
    database: Database | None = None,
) -> RawPayloadRef:
    params = {
        "fixture": fixture_id,
        "league": league,
        "season": season,
        "team": team_id,
        "player": player_id,
        "date": date,
    }
    if all(value is None for value in params.values()):
        raise ValueError("At least one injuries query parameter is required")

    client = ApiFootballClient(
        base_url=settings.api_football_base_url,
        api_key=settings.api_football_key,
        timeout_seconds=settings.request_timeout_seconds,
    )
    store = RawResponseStore(settings.raw_data_dir)
    payload = client.request_json("injuries", params=params)
    ref = store.store(
        resource="injuries",
        query_key=build_query_key(params),
        payload=payload,
    )
    if database is not None:
        register_raw_payload(database, ref)
    return ref
