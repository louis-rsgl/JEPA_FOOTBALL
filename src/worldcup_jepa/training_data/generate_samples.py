from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

from worldcup_jepa.db.models import COMPLETED_MATCH_STATUSES
from worldcup_jepa.db.session import Database
from worldcup_jepa.state.build_game_context import build_game_context
from worldcup_jepa.state.build_outcome_state import build_outcome_state
from worldcup_jepa.state.build_world_state import build_world_state
from worldcup_jepa.utils import json_dumps, row_to_dict, slugify, utc_now


@dataclass(slots=True)
class TrainingSample:
    sample_id: str
    match_id: str
    cutoff_at: str
    world_state: dict[str, Any]
    game_context: dict[str, Any]
    outcome_state: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class TrainingSampleBatchResult:
    sample_ids: list[str]
    output_paths: list[Path]

    @property
    def count(self) -> int:
        return len(self.sample_ids)


def generate_training_sample(
    database: Database,
    match_id: str,
    *,
    focus_team_ids: tuple[str, str] | None = None,
) -> TrainingSample:
    match_row = database.fetch_one(
        "SELECT * FROM matches WHERE source_id = ?",
        (match_id,),
    )
    if match_row is None:
        raise LookupError(f"Unknown match_id {match_id!r}")

    match = row_to_dict(match_row)
    cutoff_at = match["kickoff_at"]

    world_state = build_world_state(
        database,
        cutoff_at,
        focus_team_ids=focus_team_ids,
    ).to_dict()
    game_context = build_game_context(match).to_dict()
    outcome_state = build_outcome_state(database, match).to_dict()
    sample_id = f"{match_id}@{cutoff_at}"

    return TrainingSample(
        sample_id=sample_id,
        match_id=match_id,
        cutoff_at=cutoff_at,
        world_state=world_state,
        game_context=game_context,
        outcome_state=outcome_state,
    )


def persist_training_sample(
    database: Database,
    sample: TrainingSample,
) -> None:
    database.execute(
        """
        INSERT OR REPLACE INTO training_samples (
            sample_id,
            match_id,
            cutoff_at,
            world_state_json,
            game_context_json,
            outcome_state_json,
            created_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (
            sample.sample_id,
            sample.match_id,
            sample.cutoff_at,
            json_dumps(sample.world_state),
            json_dumps(sample.game_context),
            json_dumps(sample.outcome_state),
            utc_now().isoformat(),
        ),
    )


def write_training_sample(path: str | Path, sample: TrainingSample) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json_dumps(sample.to_dict()), encoding="utf-8")
    return target


def list_completed_match_ids(
    database: Database,
    *,
    competition_id: str | None = None,
    from_kickoff_at: str | None = None,
    to_kickoff_at: str | None = None,
    limit: int | None = None,
) -> list[str]:
    statuses = sorted(COMPLETED_MATCH_STATUSES)
    params: list[Any] = list(statuses)
    placeholders = ", ".join("?" for _ in statuses)
    sql = f"""
        SELECT source_id
        FROM matches
        WHERE status IN ({placeholders})
    """
    if competition_id is not None:
        sql += " AND competition_id = ?"
        params.append(competition_id)
    if from_kickoff_at is not None:
        sql += " AND kickoff_at >= ?"
        params.append(from_kickoff_at)
    if to_kickoff_at is not None:
        sql += " AND kickoff_at <= ?"
        params.append(to_kickoff_at)
    sql += " ORDER BY kickoff_at, source_id"
    if limit is not None:
        sql += " LIMIT ?"
        params.append(limit)
    return [row["source_id"] for row in database.fetch_all(sql, params)]


def generate_training_samples(
    database: Database,
    *,
    match_ids: Sequence[str] | None = None,
    competition_id: str | None = None,
    from_kickoff_at: str | None = None,
    to_kickoff_at: str | None = None,
    limit: int | None = None,
    persist_to_db: bool = True,
    output_dir: str | Path | None = None,
) -> TrainingSampleBatchResult:
    if match_ids is None:
        match_ids = list_completed_match_ids(
            database,
            competition_id=competition_id,
            from_kickoff_at=from_kickoff_at,
            to_kickoff_at=to_kickoff_at,
            limit=limit,
        )

    output_root = Path(output_dir) if output_dir is not None else None
    sample_ids: list[str] = []
    output_paths: list[Path] = []

    for match_id in match_ids:
        sample = generate_training_sample(database, match_id)
        if persist_to_db:
            persist_training_sample(database, sample)
        if output_root is not None:
            output_path = output_root / f"{slugify(sample.sample_id)}.json"
            output_paths.append(write_training_sample(output_path, sample))
        sample_ids.append(sample.sample_id)

    return TrainingSampleBatchResult(
        sample_ids=sample_ids,
        output_paths=output_paths,
    )
