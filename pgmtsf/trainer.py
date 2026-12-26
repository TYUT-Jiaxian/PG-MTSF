from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Dict, Iterable, Iterator, Mapping

import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader

from .config import ExperimentConfig
from .losses import LossBreakdown, joint_loss
from .model import PGMTSF
from .physics import HydraulicCoefficients, HydraulicPrior


@contextmanager
def trainable(parameters: Iterable[nn.Parameter], enabled: bool) -> Iterator[None]:
    parameters = list(parameters)
    original = [parameter.requires_grad for parameter in parameters]
    for parameter in parameters:
        parameter.requires_grad_(enabled)
    try:
        yield
    finally:
        for parameter, state in zip(parameters, original):
            parameter.requires_grad_(state)


class AlternatingTrainer:
    """Alternates theta (forecast) and phi (IN-Flow) updates per manuscript."""

    def __init__(self, model: PGMTSF, config: ExperimentConfig, device: torch.device) -> None:
        self.model = model.to(device)
        self.config = config
        self.device = device
        physics = config.physics
        self.prior = HydraulicPrior(
            HydraulicCoefficients(
                gate_width_m=physics.gate_width_m,
                gate_count=physics.gate_count,
                j=physics.j,
                log10_i=physics.log10_i,
                gravity=physics.gravity,
            )
        ).to(device)
        self.forecast_parameters = list(model.forecast_parameters())
        self.transformation_parameters = list(model.transformation_parameters())
        self.forecast_optimizer = torch.optim.Adam(
            self.forecast_parameters,
            lr=config.training.forecast_learning_rate,
            weight_decay=config.training.weight_decay,
        )
        self.transformation_optimizer = torch.optim.Adam(
            self.transformation_parameters,
            lr=config.training.transformation_learning_rate,
            weight_decay=config.training.weight_decay,
        )

    def _move(self, batch: Mapping[str, Tensor]) -> Dict[str, Tensor]:
        return {name: value.to(self.device) for name, value in batch.items()}

    def _loss(
        self,
        batch: Mapping[str, Tensor],
        include_distribution: bool,
        compute_monotonic: bool = True,
    ) -> LossBreakdown:
        output = self.model(batch["history"])
        p = self.config.physics
        l = self.config.loss
        gate_columns = self.config.data.gate_opening_columns
        target_gate_index = gate_columns.index(self.config.data.target_column)
        equivalent_opening = batch["gate_openings"].clone()
        equivalent_opening[:, :, target_gate_index] = output.prediction
        equivalent_opening = equivalent_opening.mean(dim=-1)
        return joint_loss(
            prediction=output.prediction,
            target=batch["target"],
            latent=output.latent_history,
            delta_head_m=batch["delta_head"],
            hydraulic_opening=equivalent_opening,
            prior=self.prior,
            maximum_gate_opening=float(p.maximum_gate_opening),
            gate_scale_to_m=p.gate_scale_to_m,
            distribution_weight=l.distribution_weight,
            physics_weight=l.physics_weight,
            bound_weight=p.bound_weight,
            monotonic_weight=p.monotonic_weight,
            include_distribution=include_distribution,
            compute_monotonic=compute_monotonic,
        )

    def train_step(self, raw_batch: Mapping[str, Tensor]) -> Dict[str, float]:
        batch = self._move(raw_batch)
        self.model.train()

        self.forecast_optimizer.zero_grad(set_to_none=True)
        with trainable(self.transformation_parameters, False):
            forecast_loss = self._loss(batch, include_distribution=False)
            forecast_loss.total.backward()
        self.forecast_optimizer.step()

        self.transformation_optimizer.zero_grad(set_to_none=True)
        with trainable(self.forecast_parameters, False):
            transformation_loss = self._loss(batch, include_distribution=True)
            transformation_loss.total.backward()
        self.transformation_optimizer.step()

        return {
            "forecast_total": float(forecast_loss.total.detach()),
            "joint_total": float(transformation_loss.total.detach()),
            "data": float(transformation_loss.data.detach()),
            "distribution": float(transformation_loss.distribution.detach()),
            "physics": float(transformation_loss.physics.detach()),
            "bound": float(transformation_loss.bound.detach()),
            "monotonic": float(transformation_loss.monotonic.detach()),
        }

    def evaluate(self, loader: DataLoader) -> Dict[str, float]:
        self.model.eval()
        sums = {"mse": 0.0, "mae": 0.0}
        observations = 0
        with torch.no_grad():
            for raw_batch in loader:
                batch = self._move(raw_batch)
                prediction = self.model(batch["history"]).prediction
                error = prediction - batch["target"]
                sums["mse"] += float(error.square().sum())
                sums["mae"] += float(error.abs().sum())
                observations += error.numel()
        return {name: value / observations for name, value in sums.items()}

    def save_checkpoint(self, path: str | Path, epoch: int, metrics: Dict[str, float]) -> None:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "epoch": epoch,
                "model_state": self.model.state_dict(),
                "forecast_optimizer_state": self.forecast_optimizer.state_dict(),
                "transformation_optimizer_state": self.transformation_optimizer.state_dict(),
                "metrics": metrics,
            },
            destination,
        )
