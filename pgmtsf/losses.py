from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn import functional as F

from .physics import HydraulicPrior


@dataclass
class LossBreakdown:
    total: Tensor
    data: Tensor
    distribution: Tensor
    physics: Tensor
    bound: Tensor
    monotonic: Tensor


def distribution_loss(latent: Tensor, eps: float = 1.0e-6) -> Tensor:
    mean = latent.mean(dim=(0, 1))
    std = torch.sqrt(latent.var(dim=(0, 1), unbiased=False) + eps)
    return mean.square().mean() + (std - 1.0).square().mean()


def physics_losses(
    prediction: Tensor,
    hydraulic_opening: Tensor,
    delta_head_m: Tensor,
    prior: HydraulicPrior,
    maximum_gate_opening: float,
    gate_scale_to_m: float,
    bound_weight: float,
    monotonic_weight: float,
    compute_monotonic: bool = True,
) -> tuple[Tensor, Tensor, Tensor]:
    upper = F.relu(prediction - maximum_gate_opening).square().mean()
    lower = F.relu(-prediction).square().mean()
    invalid_head = F.relu(-delta_head_m).square().mean()
    bound = lower + upper + invalid_head

    if compute_monotonic:
        opening_m = hydraulic_opening * gate_scale_to_m
        head = delta_head_m.detach().clone().requires_grad_(True)
        discharge = prior.representative_discharge(opening_m, head)
        derivative_opening, derivative_head = torch.autograd.grad(
            discharge.sum(),
            (opening_m, head),
            create_graph=True,
            retain_graph=True,
        )
        monotonic = F.relu(-derivative_opening).square().mean()
        monotonic = monotonic + F.relu(-derivative_head).square().mean()
    else:
        monotonic = prediction.new_zeros(())

    physics = bound_weight * bound + monotonic_weight * monotonic
    return physics, bound, monotonic


def joint_loss(
    prediction: Tensor,
    target: Tensor,
    latent: Tensor,
    delta_head_m: Tensor,
    hydraulic_opening: Tensor,
    prior: HydraulicPrior,
    maximum_gate_opening: float,
    gate_scale_to_m: float,
    distribution_weight: float,
    physics_weight: float,
    bound_weight: float,
    monotonic_weight: float,
    include_distribution: bool = True,
    compute_monotonic: bool = True,
) -> LossBreakdown:
    data = F.mse_loss(prediction, target)
    distribution = distribution_loss(latent) if include_distribution else prediction.new_zeros(())
    physics, bound, monotonic = physics_losses(
        prediction=prediction,
        hydraulic_opening=hydraulic_opening,
        delta_head_m=delta_head_m,
        prior=prior,
        maximum_gate_opening=maximum_gate_opening,
        gate_scale_to_m=gate_scale_to_m,
        bound_weight=bound_weight,
        monotonic_weight=monotonic_weight,
        compute_monotonic=compute_monotonic,
    )
    total = data + distribution_weight * distribution + physics_weight * physics
    return LossBreakdown(total, data, distribution, physics, bound, monotonic)
