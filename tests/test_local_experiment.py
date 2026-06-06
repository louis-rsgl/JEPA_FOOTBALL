from __future__ import annotations

import json
from pathlib import Path

from worldcup_jepa.config.settings import Settings
from worldcup_jepa.db.raw_payloads import register_raw_payload
from worldcup_jepa.db.session import Database
from worldcup_jepa.experiments.local_experiment import (
    LocalExperimentConfig,
    run_local_experiment,
)
from worldcup_jepa.ingestion.api_football_client import RawResponseStore
from worldcup_jepa.training.train_decoders import DecoderTrainingConfig
from worldcup_jepa.training.train_jepa import JepaTrainingConfig


def make_settings(tmp_path: Path) -> Settings:
    return Settings(
        api_football_base_url="https://example.test",
        api_football_key=None,
        project_root=tmp_path,
        database_path=tmp_path / "experiment.sqlite3",
        raw_data_dir=tmp_path / "raw",
        states_dir=tmp_path / "states",
        training_samples_dir=tmp_path / "training_samples",
        request_timeout_seconds=30,
    )


def register_completed_fixture_payloads(
    database: Database,
    raw_data_dir: Path,
) -> None:
    store = RawResponseStore(raw_data_dir)
    first_ref = store.store(
        resource="fixtures",
        query_key="date=2026-06-01",
        fetched_at="2026-06-01T22:00:00+00:00",
        payload={
            "response": [
                {
                    "fixture": {
                        "id": 123,
                        "date": "2026-06-01T20:00:00+00:00",
                        "status": {"short": "FT"},
                        "venue": {"id": 90},
                    },
                    "league": {
                        "id": 10,
                        "name": "FIFA World Cup",
                        "country": "World",
                        "season": 2026,
                        "round": "Group Stage - 1",
                    },
                    "teams": {
                        "home": {"id": 1, "name": "Canada", "national": True},
                        "away": {"id": 2, "name": "Japan", "national": True},
                    },
                    "goals": {"home": 1, "away": 0},
                }
            ]
        },
    )
    second_ref = store.store(
        resource="fixtures",
        query_key="date=2026-06-11",
        fetched_at="2026-06-11T22:00:00+00:00",
        payload={
            "response": [
                {
                    "fixture": {
                        "id": 124,
                        "date": "2026-06-11T20:00:00+00:00",
                        "status": {"short": "FT"},
                        "venue": {"id": 91},
                    },
                    "league": {
                        "id": 10,
                        "name": "FIFA World Cup",
                        "country": "World",
                        "season": 2026,
                        "round": "Group Stage - 2",
                    },
                    "teams": {
                        "home": {"id": 1, "name": "Canada", "national": True},
                        "away": {"id": 3, "name": "Brazil", "national": True},
                    },
                    "goals": {"home": 2, "away": 1},
                }
            ]
        },
    )

    register_raw_payload(database, first_ref)
    register_raw_payload(database, second_ref)


def test_run_local_experiment_flows_from_registered_payloads_to_training(
    tmp_path: Path,
) -> None:
    settings = make_settings(tmp_path)
    database = Database(settings.database_path)
    database.initialize()
    register_completed_fixture_payloads(database, settings.raw_data_dir)

    result = run_local_experiment(
        settings=settings,
        database=database,
        config=LocalExperimentConfig(
            competition_id="10",
            sample_limit=2,
            output_dir=tmp_path / "experiment-output",
            jepa_config=JepaTrainingConfig(
                batch_size=1,
                epochs=1,
                latent_dim=16,
                hidden_dim=32,
                num_layers=1,
                num_heads=4,
                mlp_ratio=2,
                dropout=0.0,
            ),
            decoder_config=DecoderTrainingConfig(
                latent_dim=16,
                hidden_dim=32,
                dropout=0.0,
                epochs=1,
                batch_size=1,
            ),
        ),
    )

    summary_path = tmp_path / "experiment-output" / "experiment_summary.json"
    sample_dir = tmp_path / "experiment-output" / "samples"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))

    assert result.sample_count == 2
    assert result.training_sample_count == 1
    assert result.evaluation_sample_count == 1
    assert result.normalization_summary["match_count"] == 2
    assert len(result.jepa_history) == 1
    assert len(result.decoder_history) == 1
    assert result.evaluation is not None
    assert result.evaluation["sample_count"] == 1
    assert result.rollout is not None
    assert result.rollout["step_count"] == 1
    assert Path(result.checkpoint_path).exists()
    assert summary["sample_count"] == 2
    assert summary["training_sample_count"] == 1
    assert summary["evaluation_sample_count"] == 1
    assert summary["evaluation"]["sample_count"] == 1
    assert summary["rollout"]["step_count"] == 1
    assert len(summary["sample_ids"]) == 2
    assert Path(summary["checkpoint_path"]).exists()
    assert len(list(sample_dir.glob("*.json"))) == 2
    assert (tmp_path / "experiment-output" / "rollout_summary.json").exists()
