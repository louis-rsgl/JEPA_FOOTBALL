from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from worldcup_jepa.models.game_conditioner import GameConditioning, GameContextConditioner
from worldcup_jepa.models.outcome_encoder import OutcomeEncoder, OutcomeEncoding
from worldcup_jepa.models.predictor import JepaPredictor
from worldcup_jepa.models.world_encoder import WorldStateEncoder, WorldStateEncoding
from worldcup_jepa.training.losses import jepa_latent_losses
from worldcup_jepa.training_data.tensorize import TensorizedBatch


@dataclass(slots=True)
class JepaForwardOutput:
    predicted_latent: torch.Tensor
    target_latent: torch.Tensor
    world_encoding: WorldStateEncoding
    game_conditioning: GameConditioning
    outcome_encoding: OutcomeEncoding
    losses: dict[str, torch.Tensor]


class JepaModel(nn.Module):
    world_encoder: WorldStateEncoder
    game_conditioner: GameContextConditioner
    predictor: JepaPredictor
    outcome_encoder: OutcomeEncoder | None

    def __init__(
        self,
        *,
        world_encoder: WorldStateEncoder,
        game_conditioner: GameContextConditioner,
        predictor: JepaPredictor,
        outcome_encoder: OutcomeEncoder | None = None,
    ) -> None:
        super().__init__()
        self.world_encoder = world_encoder
        self.game_conditioner = game_conditioner
        self.predictor = predictor
        self.outcome_encoder = outcome_encoder

    def encode_world(self, batch: TensorizedBatch) -> WorldStateEncoding:
        return self.world_encoder(
            team_features=batch.world_team_features,
            team_mask=batch.world_team_mask,
            player_features=batch.world_player_features,
            player_mask=batch.world_player_mask,
            summary_features=batch.world_summary_features,
        )

    def encode_outcome(self, batch: TensorizedBatch) -> OutcomeEncoding:
        if self.outcome_encoder is None:
            raise RuntimeError("Outcome encoder is required during training")
        return self.outcome_encoder(
            team_features=batch.outcome_team_features,
            team_mask=batch.outcome_team_mask,
            player_features=batch.outcome_player_features,
            player_mask=batch.outcome_player_mask,
            summary_features=batch.outcome_summary_features,
        )

    def predict_outcome_embedding(self, batch: TensorizedBatch) -> torch.Tensor:
        world_encoding = self.encode_world(batch)
        game_conditioning = self.game_conditioner(
            game_features=batch.game_features,
            home_team_indices=batch.home_team_indices,
            away_team_indices=batch.away_team_indices,
            world_encoding=world_encoding,
        )
        return self.predictor(
            world_encoding=world_encoding,
            game_conditioning=game_conditioning,
        )

    def forward(self, batch: TensorizedBatch) -> JepaForwardOutput:
        world_encoding = self.encode_world(batch)
        game_conditioning = self.game_conditioner(
            game_features=batch.game_features,
            home_team_indices=batch.home_team_indices,
            away_team_indices=batch.away_team_indices,
            world_encoding=world_encoding,
        )
        predicted_latent = self.predictor(
            world_encoding=world_encoding,
            game_conditioning=game_conditioning,
        )
        outcome_encoding = self.encode_outcome(batch)
        losses = jepa_latent_losses(predicted_latent, outcome_encoding.pooled)
        return JepaForwardOutput(
            predicted_latent=predicted_latent,
            target_latent=outcome_encoding.pooled,
            world_encoding=world_encoding,
            game_conditioning=game_conditioning,
            outcome_encoding=outcome_encoding,
            losses=losses,
        )
