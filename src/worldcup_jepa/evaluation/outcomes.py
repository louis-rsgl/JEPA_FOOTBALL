from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any

import torch
import torch.nn.functional as F

from worldcup_jepa.evaluation.calibration import (
    calibration_bins,
    expected_calibration_error,
    mean_brier_score,
)
from worldcup_jepa.models.decoders import OutcomeDecoderHeads
from worldcup_jepa.models.jepa_model import JepaModel
from worldcup_jepa.training.train_decoders import decode_outcome_targets
from worldcup_jepa.training.train_jepa import JepaTrainer
from worldcup_jepa.training_data.dataset import TrainingSampleDataset


WDL_LABELS = ("home_win", "draw", "away_win")


@dataclass(slots=True)
class DecoderEvaluationResult:
    sample_count: int
    wdl_accuracy: float
    wdl_nll: float
    wdl_brier: float
    expected_goals_rmse: float
    goal_difference_rmse: float
    expected_calibration_error: float
    calibration_bins: list[dict[str, float]]
    outcome_distribution: dict[str, int]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _resolve_model(model_or_trainer: JepaModel | JepaTrainer) -> JepaModel:
    if isinstance(model_or_trainer, JepaTrainer):
        return model_or_trainer.model
    return model_or_trainer


def evaluate_decoder(
    model_or_trainer: JepaModel | JepaTrainer,
    decoder: OutcomeDecoderHeads,
    dataset: TrainingSampleDataset,
    *,
    batch_size: int = 16,
    num_bins: int = 10,
) -> DecoderEvaluationResult:
    model = _resolve_model(model_or_trainer)
    model.eval()
    decoder.eval()

    sample_count = 0
    correct_count = 0
    wdl_nll_sum = 0.0
    expected_goals_squared_error = 0.0
    expected_goals_count = 0
    goal_difference_squared_error = 0.0
    outcome_rows: list[tuple[dict[str, float], str]] = []
    outcome_distribution = {label: 0 for label in WDL_LABELS}

    for batch in dataset.iter_tensorized_batches(batch_size=batch_size):
        with torch.no_grad():
            predicted_latent = model.predict_outcome_embedding(batch)
            outputs = decoder(predicted_latent)

        wdl_targets, expected_goals_targets, goal_difference_targets = (
            decode_outcome_targets(batch)
        )
        probabilities = torch.softmax(outputs["wdl_logits"], dim=-1)
        predictions = probabilities.argmax(dim=-1)

        sample_count += int(wdl_targets.numel())
        correct_count += int((predictions == wdl_targets).sum().item())
        wdl_nll_sum += float(
            F.cross_entropy(
                outputs["wdl_logits"],
                wdl_targets,
                reduction="sum",
            ).item()
        )
        expected_goals_squared_error += float(
            torch.sum((outputs["expected_goals"] - expected_goals_targets) ** 2).item()
        )
        expected_goals_count += int(expected_goals_targets.numel())
        goal_difference_squared_error += float(
            torch.sum(
                (outputs["goal_difference"] - goal_difference_targets) ** 2
            ).item()
        )

        for row_index in range(wdl_targets.shape[0]):
            actual_label = WDL_LABELS[int(wdl_targets[row_index].item())]
            outcome_distribution[actual_label] += 1
            outcome_rows.append(
                (
                    {
                        label: float(probabilities[row_index, column].item())
                        for column, label in enumerate(WDL_LABELS)
                    },
                    actual_label,
                )
            )

    if sample_count == 0:
        raise ValueError("Dataset is empty")

    return DecoderEvaluationResult(
        sample_count=sample_count,
        wdl_accuracy=correct_count / sample_count,
        wdl_nll=wdl_nll_sum / sample_count,
        wdl_brier=mean_brier_score(outcome_rows),
        expected_goals_rmse=math.sqrt(
            expected_goals_squared_error / expected_goals_count
        )
        if expected_goals_count
        else 0.0,
        goal_difference_rmse=math.sqrt(goal_difference_squared_error / sample_count),
        expected_calibration_error=expected_calibration_error(
            outcome_rows,
            num_bins=num_bins,
        ),
        calibration_bins=calibration_bins(outcome_rows, num_bins=num_bins),
        outcome_distribution=outcome_distribution,
    )
