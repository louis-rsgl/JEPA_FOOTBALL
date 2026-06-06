from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


@dataclass(slots=True)
class TransformerPoolConfig:
    latent_dim: int = 128
    num_layers: int = 2
    num_heads: int = 4
    mlp_ratio: int = 4
    dropout: float = 0.1


def build_mlp(
    input_dim: int,
    hidden_dim: int,
    output_dim: int,
    *,
    dropout: float = 0.0,
) -> nn.Sequential:
    return nn.Sequential(
        nn.LayerNorm(input_dim),
        nn.Linear(input_dim, hidden_dim),
        nn.GELU(),
        nn.Dropout(dropout),
        nn.Linear(hidden_dim, output_dim),
    )


class TransformerEntityPool(nn.Module):
    def __init__(
        self,
        *,
        team_feature_dim: int,
        player_feature_dim: int,
        summary_feature_dim: int,
        config: TransformerPoolConfig,
    ) -> None:
        super().__init__()
        self.config = config
        self.team_projection = build_mlp(
            team_feature_dim,
            config.latent_dim * config.mlp_ratio,
            config.latent_dim,
            dropout=config.dropout,
        )
        self.player_projection = build_mlp(
            player_feature_dim,
            config.latent_dim * config.mlp_ratio,
            config.latent_dim,
            dropout=config.dropout,
        )
        self.summary_projection = build_mlp(
            summary_feature_dim,
            config.latent_dim * config.mlp_ratio,
            config.latent_dim,
            dropout=config.dropout,
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=config.latent_dim,
            nhead=config.num_heads,
            dim_feedforward=config.latent_dim * config.mlp_ratio,
            dropout=config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=config.num_layers,
        )
        self.output_norm = nn.LayerNorm(config.latent_dim)

    def forward(
        self,
        *,
        team_features: torch.Tensor,
        team_mask: torch.Tensor,
        player_features: torch.Tensor,
        player_mask: torch.Tensor,
        summary_features: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        team_tokens = self.team_projection(team_features)
        player_tokens = self.player_projection(player_features)
        summary_token = self.summary_projection(summary_features).unsqueeze(1)

        batch_size = summary_features.shape[0]
        summary_mask = torch.ones((batch_size, 1), dtype=torch.bool, device=summary_features.device)
        token_mask = torch.cat([summary_mask, team_mask, player_mask], dim=1)
        tokens = torch.cat([summary_token, team_tokens, player_tokens], dim=1)
        encoded = self.transformer(tokens, src_key_padding_mask=~token_mask)
        encoded = self.output_norm(encoded)

        team_width = team_features.shape[1]
        player_width = player_features.shape[1]
        pooled = encoded[:, 0]
        encoded_team_tokens = encoded[:, 1 : 1 + team_width]
        encoded_player_tokens = encoded[:, 1 + team_width : 1 + team_width + player_width]
        return pooled, encoded_team_tokens, encoded_player_tokens, token_mask
