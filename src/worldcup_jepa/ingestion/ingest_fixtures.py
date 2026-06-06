from __future__ import annotations

from worldcup_jepa.config.settings import Settings
from worldcup_jepa.db.raw_payloads import register_raw_payload
from worldcup_jepa.db.session import Database
from worldcup_jepa.ingestion.api_football_client import (
    ApiFootballClient,
    RawPayloadRef,
    RawResponseStore,
    build_query_key,
    iter_date_range,
)


def ingest_fixtures(
    *,
    settings: Settings,
    date_from: str,
    date_to: str,
    league: str | None = None,
    season: str | None = None,
    database: Database | None = None,
) -> list[RawPayloadRef]:
    client = ApiFootballClient(
        base_url=settings.api_football_base_url,
        api_key=settings.api_football_key,
        timeout_seconds=settings.request_timeout_seconds,
    )
    store = RawResponseStore(settings.raw_data_dir)
    refs: list[RawPayloadRef] = []

    for day in iter_date_range(date_from, date_to):
        params = {
            "date": day,
            "league": league,
            "season": season,
        }
        payload = client.request_json("fixtures", params=params)
        refs.append(
            store.store(
                resource="fixtures",
                query_key=build_query_key(params),
                payload=payload,
            )
        )
        if database is not None:
            register_raw_payload(database, refs[-1])
    return refs
