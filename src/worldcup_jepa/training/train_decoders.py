from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F

from worldcup_jepa.models.decoders import OutcomeDecoderConfig, OutcomeDecoderHeads
from worldcup_jepa.models.jepa_model import JepaModel
from worldcup_jepa.training.train_jepa import JepaTrainer
from worldcup_jepa.training_data.dataset import TrainingSampleDataset
from worldcup_jepa.training_data.tensorize import TensorizedBatch


@dataclass(slots=True)
class DecoderTrainingConfig:
    latent_dim: int = 128
    hidden_dim: int = 256
    dropout: float = 0.1
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    epochs: int = 10
    batch_size: int = 16
    wdl_weight: float = 1.0
    xg_weight: float = 0.5
    goal_diff_weight: float = 0.5


def build_decoder_heads(
    config: DecoderTrainingConfig | None = None,
) -> OutcomeDecoderHeads:
    active_config = config or DecoderTrainingConfig()
    return OutcomeDecoderHeads(
        OutcomeDecoderConfig(
            latent_dim=active_config.latent_dim,
            hidden_dim=active_config.hidden_dim,
            dropout=active_config.dropout,
        )
    )


def build_decoder_optimizer(
    decoder: OutcomeDecoderHeads,
    config: DecoderTrainingConfig | None = None,
) -> torch.optim.Optimizer:
    active_config = config or DecoderTrainingConfig()
    return torch.optim.AdamW(
        decoder.parameters(),
        lr=active_config.learning_rate,
        weight_decay=active_config.weight_decay,
    )


def _resolve_model(model_or_trainer: JepaModel | JepaTrainer) -> JepaModel:
    if isinstance(model_or_trainer, JepaTrainer):
        return model_or_trainer.model
    return model_or_trainer


def decode_outcome_targets(
    batch: TensorizedBatch,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    summary = batch.outcome_summary_features
    wdl_targets = summary[:, 3:6].argmax(dim=-1)
    expected_goals_targets = summary[:, 0:2]
    goal_difference_targets = summary[:, 2:3]
    return wdl_targets, expected_goals_targets, goal_difference_targets


def train_decoder_step(
    model_or_trainer: JepaModel | JepaTrainer,
    decoder: OutcomeDecoderHeads,
    batch: TensorizedBatch,
    optimizer: torch.optim.Optimizer,
    *,
    config: DecoderTrainingConfig | None = None,
) -> dict[str, float]:
    active_config = config or DecoderTrainingConfig()
    model = _resolve_model(model_or_trainer)
    model.eval()
    decoder.train()

    with torch.no_grad():
        predicted_latent = model.predict_outcome_embedding(batch)

    wdl_targets, expected_goals_targets, goal_difference_targets = decode_outcome_targets(batch)
    optimizer.zero_grad(set_to_none=True)
    outputs = decoder(predicted_latent.detach())
    wdl_loss = F.cross_entropy(outputs["wdl_logits"], wdl_targets)
    xg_loss = F.mse_loss(outputs["expected_goals"], expected_goals_targets)
    goal_diff_loss = F.mse_loss(outputs["goal_difference"], goal_difference_targets)
    total = (
        active_config.wdl_weight * wdl_loss
        + active_config.xg_weight * xg_loss
        + active_config.goal_diff_weight * goal_diff_loss
    )
    total.backward()
    optimizer.step()

    predictions = outputs["wdl_logits"].argmax(dim=-1)
    accuracy = (predictions == wdl_targets).float().mean()
    return {
        "total": float(total.detach().cpu().item()),
        "wdl_loss": float(wdl_loss.detach().cpu().item()),
        "xg_loss": float(xg_loss.detach().cpu().item()),
        "goal_diff_loss": float(goal_diff_loss.detach().cpu().item()),
        "wdl_accuracy": float(accuracy.detach().cpu().item()),
    }


def train_decoders_epoch(
    model_or_trainer: JepaModel | JepaTrainer,
    decoder: OutcomeDecoderHeads,
    dataset: TrainingSampleDataset,
    optimizer: torch.optim.Optimizer,
    *,
    config: DecoderTrainingConfig | None = None,
) -> dict[str, float]:
    active_config = config or DecoderTrainingConfig()
    aggregated: dict[str, float] = {}
    steps = 0
    for batch in dataset.iter_tensorized_batches(batch_size=active_config.batch_size):
        metrics = train_decoder_step(
            model_or_trainer,
            decoder,
            batch,
            optimizer,
            config=active_config,
        )
        steps += 1
        for key, value in metrics.items():
            aggregated[key] = aggregated.get(key, 0.0) + value
    if steps == 0:
        raise ValueError("Dataset is empty")
    return {key: value / steps for key, value in aggregated.items()}


def train_decoders(
    model_or_trainer: JepaModel | JepaTrainer,
    dataset: TrainingSampleDataset,
    *,
    config: DecoderTrainingConfig | None = None,
) -> dict[str, Any]:
    active_config = config or DecoderTrainingConfig()
    decoder = build_decoder_heads(active_config)
    optimizer = build_decoder_optimizer(decoder, active_config)
    history: list[dict[str, float]] = []
    for _ in range(active_config.epochs):
        history.append(
            train_decoders_epoch(
                model_or_trainer,
                decoder,
                dataset,
                optimizer,
                config=active_config,
            )
        )
    return {
        "decoder": decoder,
        "history": history,
    }
