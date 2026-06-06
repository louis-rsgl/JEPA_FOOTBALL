from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from worldcup_jepa.models.components import TransformerEntityPool, TransformerPoolConfig


@dataclass(slots=True)
class WorldStateEncoderConfig:
    team_feature_dim: int
    player_feature_dim: int
    summary_feature_dim: int
    latent_dim: int = 128
    num_layers: int = 2
    num_heads: int = 4
    mlp_ratio: int = 4
    dropout: float = 0.1


@dataclass(slots=True)
class WorldStateEncoding:
    pooled: torch.Tensor
    team_tokens: torch.Tensor
    player_tokens: torch.Tensor
    token_mask: torch.Tensor


class WorldStateEncoder(nn.Module):
    def __init__(self, config: WorldStateEncoderConfig) -> None:
        super().__init__()
        self.config = config
        self.pool = TransformerEntityPool(
            team_feature_dim=config.team_feature_dim,
            player_feature_dim=config.player_feature_dim,
            summary_feature_dim=config.summary_feature_dim,
            config=TransformerPoolConfig(
                latent_dim=config.latent_dim,
                num_layers=config.num_layers,
                num_heads=config.num_heads,
                mlp_ratio=config.mlp_ratio,
                dropout=config.dropout,
            ),
        )

    def forward(
        self,
        *,
        team_features: torch.Tensor,
        team_mask: torch.Tensor,
        player_features: torch.Tensor,
        player_mask: torch.Tensor,
        summary_features: torch.Tensor,
    ) -> WorldStateEncoding:
        pooled, team_tokens, player_tokens, token_mask = self.pool(
            team_features=team_features,
            team_mask=team_mask,
            player_features=player_features,
            player_mask=player_mask,
            summary_features=summary_features,
        )
        return WorldStateEncoding(
            pooled=pooled,
            team_tokens=team_tokens,
            player_tokens=player_tokens,
            token_mask=token_mask,
        )
