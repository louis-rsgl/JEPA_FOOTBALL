from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from worldcup_jepa.config.settings import Settings
from worldcup_jepa.db.session import Database
from worldcup_jepa.evaluation.outcomes import evaluate_decoder
from worldcup_jepa.normalization.persist_fixtures import (
    persist_all_registered_fixture_payloads,
)
from worldcup_jepa.normalization.persist_injuries import (
    persist_all_registered_injuries_payloads,
)
from worldcup_jepa.normalization.persist_lineups import (
    persist_all_registered_lineups_payloads,
)
from worldcup_jepa.normalization.persist_player_stats import (
    persist_all_registered_player_stats_payloads,
)
from worldcup_jepa.normalization.persist_players import (
    persist_all_registered_players_payloads,
)
from worldcup_jepa.normalization.persist_squads import (
    persist_all_registered_squads_payloads,
)
from worldcup_jepa.normalization.persist_statistics import (
    persist_all_registered_statistics_payloads,
)
from worldcup_jepa.normalization.persist_standings import (
    persist_all_registered_standings_payloads,
)
from worldcup_jepa.simulation.rollout import rollout_dataset
from worldcup_jepa.training.checkpoints import save_training_checkpoint
from worldcup_jepa.training.train_decoders import (
    DecoderTrainingConfig,
    train_decoders,
)
from worldcup_jepa.training.train_jepa import JepaTrainingConfig, train_jepa_dataset
from worldcup_jepa.training_data.dataset import TrainingSampleDataset
from worldcup_jepa.training_data.generate_samples import generate_training_samples
from worldcup_jepa.utils import json_dumps


@dataclass(slots=True)
class LocalExperimentConfig:
    competition_id: str | None = None
    from_kickoff_at: str | None = None
    to_kickoff_at: str | None = None
    sample_limit: int | None = None
    holdout_size: int = 1
    output_dir: str | Path | None = None
    jepa_config: JepaTrainingConfig | None = None
    decoder_config: DecoderTrainingConfig | None = None


@dataclass(slots=True)
class LocalExperimentResult:
    normalization_summary: dict[str, int]
    sample_count: int
    sample_ids: list[str]
    training_sample_count: int
    evaluation_sample_count: int
    sample_output_dir: str
    checkpoint_path: str
    jepa_history: list[dict[str, float]]
    decoder_history: list[dict[str, float]]
    evaluation: dict[str, Any] | None
    rollout: dict[str, Any] | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def run_local_experiment(
    *,
    settings: Settings,
    database: Database,
    config: LocalExperimentConfig | None = None,
) -> LocalExperimentResult:
    active_config = config or LocalExperimentConfig()
    settings.ensure_directories()
    database.initialize()

    output_root = Path(
        active_config.output_dir
        or (settings.project_root / "data" / "experiments" / "local")
    )
    sample_output_dir = output_root / "samples"
    sample_output_dir.mkdir(parents=True, exist_ok=True)

    fixture_summary = persist_all_registered_fixture_payloads(database)
    injuries_summary = persist_all_registered_injuries_payloads(database)
    player_stats_summary = persist_all_registered_player_stats_payloads(database)
    player_summary = persist_all_registered_players_payloads(database)
    squad_summary = persist_all_registered_squads_payloads(database)
    lineup_summary = persist_all_registered_lineups_payloads(database)
    statistics_summary = persist_all_registered_statistics_payloads(database)
    standings_summary = persist_all_registered_standings_payloads(database)

    generation_result = generate_training_samples(
        database,
        competition_id=active_config.competition_id,
        from_kickoff_at=active_config.from_kickoff_at,
        to_kickoff_at=active_config.to_kickoff_at,
        limit=active_config.sample_limit,
        output_dir=sample_output_dir,
    )
    if generation_result.count == 0:
        raise ValueError("No completed matches were available to generate training samples")

    dataset = TrainingSampleDataset.from_database(
        database,
        sample_ids=generation_result.sample_ids,
    )
    training_dataset, evaluation_dataset = dataset.split_train_holdout(
        active_config.holdout_size
    )
    if len(training_dataset) == 0:
        raise ValueError("Training dataset is empty")

    jepa_config = active_config.jepa_config or JepaTrainingConfig()
    trainer, jepa_history = train_jepa_dataset(training_dataset, config=jepa_config)
    decoder_config = active_config.decoder_config or DecoderTrainingConfig(
        latent_dim=jepa_config.latent_dim,
    )
    decoder_result = train_decoders(
        trainer,
        training_dataset,
        config=decoder_config,
    )
    evaluation = None
    if len(evaluation_dataset) > 0:
        evaluation = evaluate_decoder(
            trainer,
            decoder_result["decoder"],
            evaluation_dataset,
            batch_size=decoder_config.batch_size,
        ).to_dict()
    rollout_source = evaluation_dataset if len(evaluation_dataset) > 0 else dataset
    rollout = rollout_dataset(
        trainer,
        decoder_result["decoder"],
        rollout_source,
    ).to_dict()
    checkpoint_path = save_training_checkpoint(
        output_root / "experiment_checkpoint.pt",
        trainer,
        decoder=decoder_result["decoder"],
        metadata={
            "sample_count": generation_result.count,
            "sample_ids": generation_result.sample_ids,
            "training_sample_count": len(training_dataset),
            "evaluation_sample_count": len(evaluation_dataset),
        },
    )

    result = LocalExperimentResult(
        normalization_summary={
            "match_count": fixture_summary.match_count,
            "availability_count": injuries_summary.availability_count,
            "player_match_stat_count": player_stats_summary.player_match_stat_count,
            "player_count": player_summary.player_count,
            "squad_membership_count": squad_summary.squad_membership_count,
            "appearance_count": lineup_summary.appearance_count,
            "team_match_stat_count": statistics_summary.stat_count,
            "standings_count": standings_summary.standings_count,
        },
        sample_count=generation_result.count,
        sample_ids=generation_result.sample_ids,
        training_sample_count=len(training_dataset),
        evaluation_sample_count=len(evaluation_dataset),
        sample_output_dir=str(sample_output_dir),
        checkpoint_path=str(checkpoint_path),
        jepa_history=jepa_history,
        decoder_history=decoder_result["history"],
        evaluation=evaluation,
        rollout=rollout,
    )
    summary_path = output_root / "experiment_summary.json"
    summary_path.write_text(json_dumps(result.to_dict()), encoding="utf-8")
    (output_root / "rollout_summary.json").write_text(
        json_dumps(rollout),
        encoding="utf-8",
    )
    return result
