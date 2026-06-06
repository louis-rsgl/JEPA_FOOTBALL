from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from worldcup_jepa.models.components import build_mlp
from worldcup_jepa.models.game_conditioner import GameConditioning
from worldcup_jepa.models.world_encoder import WorldStateEncoding


@dataclass(slots=True)
class PredictorConfig:
    latent_dim: int = 128
    hidden_dim: int = 256
    dropout: float = 0.1


class JepaPredictor(nn.Module):
    def __init__(self, config: PredictorConfig) -> None:
        super().__init__()
        self.config = config
        self.delta = build_mlp(
            config.latent_dim * 2,
            config.hidden_dim,
            config.latent_dim,
            dropout=config.dropout,
        )
        self.output_norm = nn.LayerNorm(config.latent_dim)

    def forward(
        self,
        *,
        world_encoding: WorldStateEncoding,
        game_conditioning: GameConditioning,
    ) -> torch.Tensor:
        predicted_delta = self.delta(
            torch.cat([world_encoding.pooled, game_conditioning.latent], dim=-1)
        )
        return self.output_norm(world_encoding.pooled + predicted_delta)
