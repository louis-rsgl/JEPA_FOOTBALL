from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import torch

from worldcup_jepa.evaluation.outcomes import WDL_LABELS, evaluate_decoder
from worldcup_jepa.models.decoders import OutcomeDecoderHeads
from worldcup_jepa.models.jepa_model import JepaModel
from worldcup_jepa.training.train_decoders import decode_outcome_targets
from worldcup_jepa.training.train_jepa import JepaTrainer
from worldcup_jepa.training_data.dataset import TrainingSampleDataset, tensorize_samples


@dataclass(slots=True)
class RolloutStep:
    step_index: int
    sample_id: str
    match_id: str
    latent_norm: float
    predicted_result: str
    actual_result: str
    predicted_probabilities: dict[str, float]
    predicted_expected_goals: list[float]
    actual_expected_goals: list[float]
    predicted_goal_difference: float
    actual_goal_difference: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class LatentRolloutResult:
    step_count: int
    mean_latent_norm: float
    steps: list[dict[str, Any]]
    evaluation: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _resolve_model(model_or_trainer: JepaModel | JepaTrainer) -> JepaModel:
    if isinstance(model_or_trainer, JepaTrainer):
        return model_or_trainer.model
    return model_or_trainer


def rollout_dataset(
    model_or_trainer: JepaModel | JepaTrainer,
    decoder: OutcomeDecoderHeads,
    dataset: TrainingSampleDataset,
    *,
    max_steps: int | None = None,
) -> LatentRolloutResult:
    model = _resolve_model(model_or_trainer)
    model.eval()
    decoder.eval()

    selected_samples = list(dataset.samples)
    if max_steps is not None:
        if max_steps <= 0:
            raise ValueError("max_steps must be positive when provided")
        selected_samples = selected_samples[:max_steps]
    rollout_dataset = TrainingSampleDataset(selected_samples)
    if len(rollout_dataset) == 0:
        raise ValueError("Dataset is empty")

    steps: list[dict[str, Any]] = []
    latent_norm_sum = 0.0
    for step_index, sample in enumerate(rollout_dataset):
        batch = tensorize_samples([sample])
        with torch.no_grad():
            predicted_latent = model.predict_outcome_embedding(batch)
            outputs = decoder(predicted_latent)

        probabilities = torch.softmax(outputs["wdl_logits"], dim=-1)[0]
        predicted_result = WDL_LABELS[int(probabilities.argmax().item())]
        wdl_targets, expected_goals_targets, goal_difference_targets = (
            decode_outcome_targets(batch)
        )
        actual_result = WDL_LABELS[int(wdl_targets[0].item())]
        latent_norm = float(predicted_latent.norm(dim=-1).mean().item())
        latent_norm_sum += latent_norm

        steps.append(
            RolloutStep(
                step_index=step_index,
                sample_id=sample.sample_id,
                match_id=sample.match_id,
                latent_norm=latent_norm,
                predicted_result=predicted_result,
                actual_result=actual_result,
                predicted_probabilities={
                    label: float(probabilities[column].item())
                    for column, label in enumerate(WDL_LABELS)
                },
                predicted_expected_goals=[
                    float(value)
                    for value in outputs["expected_goals"][0].detach().cpu().tolist()
                ],
                actual_expected_goals=[
                    float(value)
                    for value in expected_goals_targets[0].detach().cpu().tolist()
                ],
                predicted_goal_difference=float(
                    outputs["goal_difference"][0, 0].detach().cpu().item()
                ),
                actual_goal_difference=float(
                    goal_difference_targets[0, 0].detach().cpu().item()
                ),
            ).to_dict()
        )

    evaluation = evaluate_decoder(
        model_or_trainer,
        decoder,
        rollout_dataset,
        batch_size=1,
    ).to_dict()
    return LatentRolloutResult(
        step_count=len(steps),
        mean_latent_norm=latent_norm_sum / len(steps),
        steps=steps,
        evaluation=evaluation,
    )
