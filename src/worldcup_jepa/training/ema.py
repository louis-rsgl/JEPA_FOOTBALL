from __future__ import annotations

from copy import deepcopy

from torch import nn


def build_ema_copy(module: nn.Module) -> nn.Module:
    ema_module = deepcopy(module)
    ema_module.requires_grad_(False)
    ema_module.eval()
    return ema_module


def update_ema_module(
    target_module: nn.Module,
    source_module: nn.Module,
    *,
    momentum: float,
) -> None:
    if not 0.0 <= momentum <= 1.0:
        raise ValueError("momentum must be between 0 and 1")

    with_target = dict(target_module.named_parameters())
    with_source = dict(source_module.named_parameters())
    for name, target_param in with_target.items():
        source_param = with_source[name]
        target_param.data.mul_(momentum).add_(source_param.data, alpha=1.0 - momentum)

    target_buffers = dict(target_module.named_buffers())
    source_buffers = dict(source_module.named_buffers())
    for name, target_buffer in target_buffers.items():
        source_buffer = source_buffers[name]
        target_buffer.data.copy_(source_buffer.data)
