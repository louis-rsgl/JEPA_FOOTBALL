from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from worldcup_jepa.models.components import build_mlp
from worldcup_jepa.models.world_encoder import WorldStateEncoding


@dataclass(slots=True)
class GameContextConditionerConfig:
    game_feature_dim: int
    latent_dim: int = 128
    hidden_dim: int = 256
    dropout: float = 0.1


@dataclass(slots=True)
class GameConditioning:
    latent: torch.Tensor
    home_team_latent: torch.Tensor
    away_team_latent: torch.Tensor


class GameContextConditioner(nn.Module):
    def __init__(self, config: GameContextConditionerConfig) -> None:
        super().__init__()
        self.config = config
        self.game_projection = build_mlp(
            config.game_feature_dim,
            config.hidden_dim,
            config.latent_dim,
            dropout=config.dropout,
        )
        self.fusion = build_mlp(
            config.latent_dim * 3,
            config.hidden_dim,
            config.latent_dim,
            dropout=config.dropout,
        )

    def _gather_team_tokens(
        self,
        team_tokens: torch.Tensor,
        indices: torch.Tensor,
    ) -> torch.Tensor:
        batch_size, _, latent_dim = team_tokens.shape
        gathered = torch.zeros(
            (batch_size, latent_dim),
            dtype=team_tokens.dtype,
            device=team_tokens.device,
        )
        valid = indices >= 0
        if valid.any():
            batch_indices = torch.arange(batch_size, device=team_tokens.device)[valid]
            gathered[valid] = team_tokens[batch_indices, indices[valid]]
        return gathered

    def forward(
        self,
        *,
        game_features: torch.Tensor,
        home_team_indices: torch.Tensor,
        away_team_indices: torch.Tensor,
        world_encoding: WorldStateEncoding,
    ) -> GameConditioning:
        game_latent = self.game_projection(game_features)
        home_team_latent = self._gather_team_tokens(
            world_encoding.team_tokens,
            home_team_indices,
        )
        away_team_latent = self._gather_team_tokens(
            world_encoding.team_tokens,
            away_team_indices,
        )
        latent = self.fusion(
            torch.cat([game_latent, home_team_latent, away_team_latent], dim=-1)
        )
        return GameConditioning(
            latent=latent,
            home_team_latent=home_team_latent,
            away_team_latent=away_team_latent,
        )
