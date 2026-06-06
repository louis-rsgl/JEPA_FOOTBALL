from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch

from worldcup_jepa.models.decoders import OutcomeDecoderHeads
from worldcup_jepa.training.train_decoders import (
    DecoderTrainingConfig,
    build_decoder_heads,
    build_decoder_optimizer,
)
from worldcup_jepa.training.train_jepa import (
    JepaTrainer,
    JepaTrainingConfig,
    build_default_jepa_model,
    build_optimizer,
)


@dataclass(slots=True)
class LoadedTrainingArtifacts:
    trainer: JepaTrainer
    decoder: OutcomeDecoderHeads | None
    optimizer: torch.optim.Optimizer | None
    decoder_optimizer: torch.optim.Optimizer | None
    metadata: dict[str, Any]


def save_training_checkpoint(
    path: str | Path,
    trainer: JepaTrainer,
    *,
    decoder: OutcomeDecoderHeads | None = None,
    optimizer: torch.optim.Optimizer | None = None,
    decoder_optimizer: torch.optim.Optimizer | None = None,
    metadata: dict[str, Any] | None = None,
) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)

    payload: dict[str, Any] = {
        "jepa_config": asdict(trainer.config),
        "model_state": trainer.model.state_dict(),
        "target_outcome_encoder_state": trainer.target_outcome_encoder.state_dict(),
        "optimizer_state": optimizer.state_dict() if optimizer is not None else None,
        "decoder_config": asdict(decoder.config) if decoder is not None else None,
        "decoder_state": decoder.state_dict() if decoder is not None else None,
        "decoder_optimizer_state": (
            decoder_optimizer.state_dict() if decoder_optimizer is not None else None
        ),
        "metadata": metadata or {},
    }
    torch.save(payload, target)
    return target


def load_training_checkpoint(
    path: str | Path,
    *,
    map_location: str | torch.device = "cpu",
) -> LoadedTrainingArtifacts:
    payload = torch.load(Path(path), map_location=map_location)
    jepa_config = JepaTrainingConfig(**payload["jepa_config"])
    trainer = JepaTrainer(
        build_default_jepa_model(jepa_config),
        config=jepa_config,
    )
    trainer.model.load_state_dict(payload["model_state"])
    trainer.target_outcome_encoder.load_state_dict(
        payload["target_outcome_encoder_state"]
    )

    optimizer = None
    optimizer_state = payload.get("optimizer_state")
    if optimizer_state is not None:
        optimizer = build_optimizer(trainer.model, jepa_config)
        optimizer.load_state_dict(optimizer_state)

    decoder = None
    decoder_optimizer = None
    decoder_state = payload.get("decoder_state")
    if decoder_state is not None:
        decoder_config = DecoderTrainingConfig(**payload["decoder_config"])
        decoder = build_decoder_heads(decoder_config)
        decoder.load_state_dict(decoder_state)

        decoder_optimizer_state = payload.get("decoder_optimizer_state")
        if decoder_optimizer_state is not None:
            decoder_optimizer = build_decoder_optimizer(decoder, decoder_config)
            decoder_optimizer.load_state_dict(decoder_optimizer_state)

    return LoadedTrainingArtifacts(
        trainer=trainer,
        decoder=decoder,
        optimizer=optimizer,
        decoder_optimizer=decoder_optimizer,
        metadata=dict(payload.get("metadata", {})),
    )
