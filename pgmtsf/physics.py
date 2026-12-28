from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np
import torch
from torch import Tensor, nn


@dataclass(frozen=True)
class HydraulicCoefficients:
    gate_width_m: float
    gate_count: int
    j: float
    log10_i: float
    gravity: float = 9.81

    @property
    def i(self) -> float:
        return 10.0 ** self.log10_i


class HydraulicPrior(nn.Module):
    """Frozen Buckingham-Pi sluice-gate relation.

    The manuscript defines the calibrated relation as

        delta_h / e = i (K_b / e)^j,

    where K_b = q^(2/3) b^(-2/3) g^(-1/3). Solving the relation for K_b gives the
    differentiable representative-gate discharge used by the hydraulic prior.
    The station coefficients are those reported in Appendix B and can be
    independently checked with the training-only calibration script.
    """

    def __init__(self, coefficients: HydraulicCoefficients, eps: float = 1.0e-8) -> None:
        super().__init__()
        self.coefficients = coefficients
        self.eps = eps

    def representative_discharge(self, opening_m: Tensor, delta_head_m: Tensor) -> Tensor:
        e = opening_m.clamp_min(self.eps)
        head = delta_head_m.clamp_min(self.eps)
        c = self.coefficients
        dimensionless_head = head / e
        dimensionless_k = torch.pow(dimensionless_head / c.i, 1.0 / c.j)
        hydraulic_length = e * dimensionless_k
        return c.gate_width_m * torch.sqrt(c.gravity * hydraulic_length.pow(3))

    def total_discharge(self, opening_m: Tensor, delta_head_m: Tensor) -> Tensor:
        return self.coefficients.gate_count * self.representative_discharge(
            opening_m, delta_head_m
        )


def calibrate_hydraulic_relation(
    total_discharge: np.ndarray,
    opening_m: np.ndarray,
    delta_head_m: np.ndarray,
    gate_width_m: float,
    gate_count: int,
    gravity: float = 9.81,
) -> Dict[str, float]:
    """Fit the manuscript relation log10(delta_h/e) = j log10(K_b/e) + log10(i)."""
    q = np.asarray(total_discharge, dtype=float) / float(gate_count)
    e = np.asarray(opening_m, dtype=float)
    head = np.asarray(delta_head_m, dtype=float)
    valid = np.isfinite(q) & np.isfinite(e) & np.isfinite(head) & (q > 0) & (e > 0) & (head > 0)
    if valid.sum() < 3:
        raise ValueError("At least three positive, finite training records are required")
    q, e, head = q[valid], e[valid], head[valid]
    k_b = np.power(q, 2.0 / 3.0) * np.power(gate_width_m, -2.0 / 3.0) * np.power(gravity, -1.0 / 3.0)
    x = np.log10(k_b / e)
    y = np.log10(head / e)
    j, log10_i = np.polyfit(x, y, 1)
    predicted = j * x + log10_i
    residual = np.square(y - predicted).sum()
    total = np.square(y - y.mean()).sum()
    r_squared = 1.0 - residual / total if total > 0 else 1.0
    return {
        "relation": "delta_h/e = i (K_b/e)^j",
        "regression_x": "log10(K_b/e)",
        "regression_y": "log10(delta_h/e)",
        "j": float(j),
        "log10_i": float(log10_i),
        "i": float(10.0 ** log10_i),
        "r_squared": float(r_squared),
        "records_used": int(valid.sum()),
    }
