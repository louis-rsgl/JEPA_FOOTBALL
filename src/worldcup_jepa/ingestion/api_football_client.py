from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping
from urllib.parse import parse_qsl, urlencode
from urllib.request import Request, urlopen

from worldcup_jepa.utils import json_dumps, slugify, utc_now


@dataclass(slots=True)
class RawPayloadRef:
    resource: str
    query_key: str
    fetched_at: str
    payload_path: Path
    payload_sha256: str


class ApiFootballClient:
    def __init__(self, *, base_url: str, api_key: str | None, timeout_seconds: int = 30):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout_seconds = timeout_seconds

    def request_json(
        self,
        endpoint: str,
        *,
        params: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        if not self.api_key:
            raise RuntimeError("API_FOOTBALL_KEY is required for ingestion")

        clean_params = {key: value for key, value in (params or {}).items() if value is not None}
        url = f"{self.base_url}/{endpoint.lstrip('/')}"
        if clean_params:
            url = f"{url}?{urlencode(clean_params)}"

        request = Request(
            url,
            headers={
                "Accept": "application/json",
                "x-apisports-key": self.api_key,
            },
        )
        with urlopen(request, timeout=self.timeout_seconds) as response:
            payload = response.read().decode("utf-8")
        return json.loads(payload)


class RawResponseStore:
    def __init__(self, root: str | Path):
        self.root = Path(root)

    def store(
        self,
        *,
        resource: str,
        query_key: str,
        payload: Mapping[str, Any],
        fetched_at: str | None = None,
    ) -> RawPayloadRef:
        fetched_at = fetched_at or utc_now().isoformat()
        payload_text = json_dumps(payload)
        payload_sha256 = hashlib.sha256(payload_text.encode("utf-8")).hexdigest()

        day_dir = self.root / resource / fetched_at[:10]
        day_dir.mkdir(parents=True, exist_ok=True)
        filename = f"{fetched_at[11:19].replace(':', '')}_{slugify(query_key)}_{payload_sha256[:12]}.json"
        payload_path = day_dir / filename
        payload_path.write_text(payload_text, encoding="utf-8")

        return RawPayloadRef(
            resource=resource,
            query_key=query_key,
            fetched_at=fetched_at,
            payload_path=payload_path,
            payload_sha256=payload_sha256,
        )


def build_query_key(params: Mapping[str, Any]) -> str:
    pieces = [f"{key}={value}" for key, value in sorted(params.items()) if value is not None]
    return "&".join(pieces) or "all"


def parse_query_key(query_key: str) -> dict[str, str]:
    if not query_key or query_key == "all":
        return {}
    return dict(parse_qsl(query_key, keep_blank_values=True))


def iter_date_range(date_from: str, date_to: str) -> list[str]:
    start = date.fromisoformat(date_from)
    end = date.fromisoformat(date_to)
    if end < start:
        raise ValueError("date_to must be on or after date_from")
    current = start
    output: list[str] = []
    while current <= end:
        output.append(current.isoformat())
        current += timedelta(days=1)
    return output
