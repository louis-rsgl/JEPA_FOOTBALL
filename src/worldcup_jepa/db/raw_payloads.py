from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

from worldcup_jepa.db.session import Database
from worldcup_jepa.ingestion.api_football_client import RawPayloadRef


@dataclass(slots=True)
class StoredRawPayload:
    resource: str
    query_key: str
    fetched_at: str
    payload_path: Path
    payload_sha256: str

    def read_json(self) -> dict[str, Any]:
        return json.loads(self.payload_path.read_text(encoding="utf-8"))


def register_raw_payload(database: Database, ref: RawPayloadRef) -> None:
    database.execute(
        """
        INSERT OR IGNORE INTO raw_payloads (
            resource,
            query_key,
            fetched_at,
            payload_path,
            payload_sha256
        )
        VALUES (?, ?, ?, ?, ?)
        """,
        (
            ref.resource,
            ref.query_key,
            ref.fetched_at,
            str(ref.payload_path),
            ref.payload_sha256,
        ),
    )


def list_raw_payloads(
    database: Database,
    *,
    resource: str | None = None,
) -> list[StoredRawPayload]:
    sql = """
        SELECT resource, query_key, fetched_at, payload_path, payload_sha256
        FROM raw_payloads
    """
    params: list[str] = []
    if resource is not None:
        sql += " WHERE resource = ?"
        params.append(resource)
    sql += " ORDER BY fetched_at, id"

    rows = database.fetch_all(sql, params)
    return [
        StoredRawPayload(
            resource=row["resource"],
            query_key=row["query_key"],
            fetched_at=row["fetched_at"],
            payload_path=Path(row["payload_path"]),
            payload_sha256=row["payload_sha256"],
        )
        for row in rows
    ]
