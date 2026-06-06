from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from worldcup_jepa.models.game_conditioner import (
    GameContextConditioner,
    GameContextConditionerConfig,
)
from worldcup_jepa.models.jepa_model import JepaModel
from worldcup_jepa.models.outcome_encoder import OutcomeEncoder, OutcomeEncoderConfig
from worldcup_jepa.models.predictor import JepaPredictor, PredictorConfig
from worldcup_jepa.models.world_encoder import WorldStateEncoder, WorldStateEncoderConfig
from worldcup_jepa.training.ema import build_ema_copy, update_ema_module
from worldcup_jepa.training.losses import jepa_latent_losses
from worldcup_jepa.training_data.dataset import TrainingSampleDataset
from worldcup_jepa.training_data.tensorize import (
    GAME_FEATURES,
    OUTCOME_PLAYER_FEATURES,
    OUTCOME_SUMMARY_FEATURES,
    OUTCOME_TEAM_FEATURES,
    TensorizedBatch,
    WORLD_PLAYER_FEATURES,
    WORLD_SUMMARY_FEATURES,
    WORLD_TEAM_FEATURES,
)

@dataclass(slots=True)
class JepaTrainingConfig:
    batch_size: int = 16
    learning_rate: float = 1e-4
    epochs: int = 10
    latent_dim: int = 128
    hidden_dim: int = 256
    num_layers: int = 2
    num_heads: int = 4
    mlp_ratio: int = 4
    dropout: float = 0.1
    weight_decay: float = 1e-4
    ema_momentum: float = 0.99
    target_anchor_weight: float = 0.25


def build_default_jepa_model(config: JepaTrainingConfig | None = None) -> JepaModel:
    config = config or JepaTrainingConfig()
    return JepaModel(
        world_encoder=WorldStateEncoder(
            WorldStateEncoderConfig(
                team_feature_dim=len(WORLD_TEAM_FEATURES),
                player_feature_dim=len(WORLD_PLAYER_FEATURES),
                summary_feature_dim=len(WORLD_SUMMARY_FEATURES),
                latent_dim=config.latent_dim,
                num_layers=config.num_layers,
                num_heads=config.num_heads,
                mlp_ratio=config.mlp_ratio,
                dropout=config.dropout,
            )
        ),
        game_conditioner=GameContextConditioner(
            GameContextConditionerConfig(
                game_feature_dim=len(GAME_FEATURES),
                latent_dim=config.latent_dim,
                hidden_dim=config.hidden_dim,
                dropout=config.dropout,
            )
        ),
        predictor=JepaPredictor(
            PredictorConfig(
                latent_dim=config.latent_dim,
                hidden_dim=config.hidden_dim,
                dropout=config.dropout,
            )
        ),
        outcome_encoder=OutcomeEncoder(
            OutcomeEncoderConfig(
                team_feature_dim=len(OUTCOME_TEAM_FEATURES),
                player_feature_dim=len(OUTCOME_PLAYER_FEATURES),
                summary_feature_dim=len(OUTCOME_SUMMARY_FEATURES),
                latent_dim=config.latent_dim,
                num_layers=config.num_layers,
                num_heads=config.num_heads,
                mlp_ratio=config.mlp_ratio,
                dropout=config.dropout,
            )
        ),
    )


def build_optimizer(
    model: JepaModel,
    config: JepaTrainingConfig | None = None,
) -> torch.optim.Optimizer:
    config = config or JepaTrainingConfig()
    return torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )


class JepaTrainer(nn.Module):
    def __init__(
        self,
        model: JepaModel,
        *,
        config: JepaTrainingConfig | None = None,
    ) -> None:
        super().__init__()
        if model.outcome_encoder is None:
            raise ValueError("JepaTrainer requires a model with an outcome encoder")
        self.model = model
        self.config = config or JepaTrainingConfig()
        self.target_outcome_encoder = build_ema_copy(model.outcome_encoder)

    def compute_losses(self, batch: TensorizedBatch) -> dict[str, torch.Tensor]:
        world_encoding = self.model.encode_world(batch)
        game_conditioning = self.model.game_conditioner(
            game_features=batch.game_features,
            home_team_indices=batch.home_team_indices,
            away_team_indices=batch.away_team_indices,
            world_encoding=world_encoding,
        )
        predicted_latent = self.model.predictor(
            world_encoding=world_encoding,
            game_conditioning=game_conditioning,
        )
        online_outcome = self.model.encode_outcome(batch).pooled
        with torch.no_grad():
            target_outcome = self.target_outcome_encoder(
                team_features=batch.outcome_team_features,
                team_mask=batch.outcome_team_mask,
                player_features=batch.outcome_player_features,
                player_mask=batch.outcome_player_mask,
                summary_features=batch.outcome_summary_features,
            ).pooled

        predictor_losses = jepa_latent_losses(predicted_latent, target_outcome)
        anchor_losses = jepa_latent_losses(
            online_outcome,
            target_outcome,
            cosine_weight=0.5,
            variance_weight=0.05,
        )
        total = predictor_losses["total"] + (
            self.config.target_anchor_weight * anchor_losses["total"]
        )
        return {
            "total": total,
            "predictor_total": predictor_losses["total"],
            "predictor_l2": predictor_losses["l2"],
            "predictor_cosine": predictor_losses["cosine"],
            "predictor_variance": predictor_losses["variance"],
            "anchor_total": anchor_losses["total"],
            "anchor_l2": anchor_losses["l2"],
            "anchor_cosine": anchor_losses["cosine"],
            "anchor_variance": anchor_losses["variance"],
        }

    def step(
        self,
        batch: TensorizedBatch,
        optimizer: torch.optim.Optimizer,
    ) -> dict[str, float]:
        self.model.train()
        optimizer.zero_grad(set_to_none=True)
        losses = self.compute_losses(batch)
        losses["total"].backward()
        optimizer.step()
        update_ema_module(
            self.target_outcome_encoder,
            self.model.outcome_encoder,
            momentum=self.config.ema_momentum,
        )
        return {
            key: float(value.detach().cpu().item())
            for key, value in losses.items()
        }


def train_jepa_step(
    model: JepaModel,
    batch: TensorizedBatch,
    optimizer: torch.optim.Optimizer,
    *,
    config: JepaTrainingConfig | None = None,
    trainer: JepaTrainer | None = None,
) -> dict[str, float]:
    active_trainer = trainer or JepaTrainer(model, config=config)
    return active_trainer.step(batch, optimizer)


def train_jepa_epoch(
    trainer: JepaTrainer,
    dataset: TrainingSampleDataset,
    optimizer: torch.optim.Optimizer,
    *,
    batch_size: int | None = None,
) -> dict[str, float]:
    active_batch_size = batch_size or trainer.config.batch_size
    aggregated: dict[str, float] = {}
    steps = 0
    for batch in dataset.iter_tensorized_batches(batch_size=active_batch_size):
        losses = trainer.step(batch, optimizer)
        steps += 1
        for key, value in losses.items():
            aggregated[key] = aggregated.get(key, 0.0) + value
    if steps == 0:
        raise ValueError("Dataset is empty")
    return {key: value / steps for key, value in aggregated.items()}


def train_jepa_dataset(
    dataset: TrainingSampleDataset,
    *,
    config: JepaTrainingConfig | None = None,
) -> tuple[JepaTrainer, list[dict[str, float]]]:
    active_config = config or JepaTrainingConfig()
    model = build_default_jepa_model(active_config)
    trainer = JepaTrainer(model, config=active_config)
    optimizer = build_optimizer(model, active_config)
    history: list[dict[str, float]] = []
    for _ in range(active_config.epochs):
        history.append(
            train_jepa_epoch(
                trainer,
                dataset,
                optimizer,
                batch_size=active_config.batch_size,
            )
        )
    return trainer, history


def train_jepa(
    batch: TensorizedBatch | TrainingSampleDataset,
    *,
    config: JepaTrainingConfig | None = None,
) -> dict[str, Any]:
    active_config = config or JepaTrainingConfig()
    if isinstance(batch, TrainingSampleDataset):
        trainer, history = train_jepa_dataset(batch, config=active_config)
        return {
            "history": history,
            "trainer": trainer,
        }
    model = build_default_jepa_model(active_config)
    optimizer = build_optimizer(model, active_config)
    trainer = JepaTrainer(model, config=active_config)
    return train_jepa_step(
        model,
        batch,
        optimizer,
        config=active_config,
        trainer=trainer,
    )
