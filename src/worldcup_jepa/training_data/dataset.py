from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Iterator, Sequence

from worldcup_jepa.db.session import Database
from worldcup_jepa.training_data.generate_samples import TrainingSample
from worldcup_jepa.training_data.tensorize import (
    TensorizedBatch,
    collate_tensorized_samples,
    tensorize_training_sample,
)


@dataclass(slots=True)
class StoredTrainingSample:
    sample_id: str
    match_id: str
    cutoff_at: str
    world_state: dict[str, Any]
    game_context: dict[str, Any]
    outcome_state: dict[str, Any]

    def to_training_sample(self) -> TrainingSample:
        return TrainingSample(
            sample_id=self.sample_id,
            match_id=self.match_id,
            cutoff_at=self.cutoff_at,
            world_state=self.world_state,
            game_context=self.game_context,
            outcome_state=self.outcome_state,
        )


class TrainingSampleDataset:
    def __init__(self, samples: list[StoredTrainingSample]):
        self.samples = samples

    def __len__(self) -> int:
        return len(self.samples)

    def __iter__(self) -> Iterator[StoredTrainingSample]:
        return iter(self.samples)

    def __getitem__(self, index: int) -> StoredTrainingSample:
        return self.samples[index]

    def split_train_holdout(
        self,
        holdout_size: int,
    ) -> tuple["TrainingSampleDataset", "TrainingSampleDataset"]:
        if holdout_size < 0:
            raise ValueError("holdout_size must be non-negative")
        if holdout_size == 0 or holdout_size >= len(self.samples):
            return TrainingSampleDataset(list(self.samples)), TrainingSampleDataset([])
        return (
            TrainingSampleDataset(list(self.samples[:-holdout_size])),
            TrainingSampleDataset(list(self.samples[-holdout_size:])),
        )

    @classmethod
    def from_directory(cls, directory: str | Path) -> "TrainingSampleDataset":
        root = Path(directory)
        samples: list[StoredTrainingSample] = []
        for path in sorted(root.glob("*.json")):
            payload = json.loads(path.read_text(encoding="utf-8"))
            samples.append(
                StoredTrainingSample(
                    sample_id=payload["sample_id"],
                    match_id=payload["match_id"],
                    cutoff_at=payload["cutoff_at"],
                    world_state=payload["world_state"],
                    game_context=payload["game_context"],
                    outcome_state=payload["outcome_state"],
                )
            )
        return cls(samples)

    @classmethod
    def from_database(
        cls,
        database: Database,
        *,
        limit: int | None = None,
        sample_ids: Sequence[str] | None = None,
    ) -> "TrainingSampleDataset":
        sql = """
            SELECT sample_id, match_id, cutoff_at, world_state_json, game_context_json, outcome_state_json
            FROM training_samples
        """
        params: list[Any] = []
        if sample_ids:
            placeholders = ", ".join("?" for _ in sample_ids)
            sql += f" WHERE sample_id IN ({placeholders})"
            params.extend(sample_ids)
        sql += """
            ORDER BY cutoff_at, sample_id
        """
        if limit is not None:
            sql += " LIMIT ?"
            params.append(limit)
        rows = database.fetch_all(sql, params)
        samples = [
            StoredTrainingSample(
                sample_id=row["sample_id"],
                match_id=row["match_id"],
                cutoff_at=row["cutoff_at"],
                world_state=json.loads(row["world_state_json"]),
                game_context=json.loads(row["game_context_json"]),
                outcome_state=json.loads(row["outcome_state_json"]),
            )
            for row in rows
        ]
        return cls(samples)

    def to_training_samples(self) -> list[TrainingSample]:
        return [sample.to_training_sample() for sample in self.samples]

    def iter_tensorized_batches(
        self,
        *,
        batch_size: int,
    ) -> Iterator[TensorizedBatch]:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        batch: list[TrainingSample] = []
        for sample in self.samples:
            batch.append(sample.to_training_sample())
            if len(batch) == batch_size:
                yield collate_tensorized_samples(
                    [tensorize_training_sample(item) for item in batch]
                )
                batch = []
        if batch:
            yield collate_tensorized_samples(
                [tensorize_training_sample(item) for item in batch]
            )


def tensorize_samples(samples: Sequence[StoredTrainingSample]) -> TensorizedBatch:
    return collate_tensorized_samples(
        [tensorize_training_sample(sample.to_training_sample()) for sample in samples]
    )
