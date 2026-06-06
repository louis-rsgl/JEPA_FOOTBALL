from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from worldcup_jepa.models.components import build_mlp


@dataclass(slots=True)
class OutcomeDecoderConfig:
    latent_dim: int = 128
    hidden_dim: int = 256
    dropout: float = 0.1


class OutcomeDecoderHeads(nn.Module):
    def __init__(self, config: OutcomeDecoderConfig) -> None:
        super().__init__()
        self.config = config
        self.backbone = build_mlp(
            config.latent_dim,
            config.hidden_dim,
            config.hidden_dim,
            dropout=config.dropout,
        )
        self.wdl_head = nn.Linear(config.hidden_dim, 3)
        self.expected_goals_head = nn.Linear(config.hidden_dim, 2)
        self.goal_difference_head = nn.Linear(config.hidden_dim, 1)

    def forward(self, predicted_outcome: torch.Tensor) -> dict[str, torch.Tensor]:
        hidden = self.backbone(predicted_outcome)
        return {
            "wdl_logits": self.wdl_head(hidden),
            "expected_goals": torch.relu(self.expected_goals_head(hidden)),
            "goal_difference": self.goal_difference_head(hidden),
        }
