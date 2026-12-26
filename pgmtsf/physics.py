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

    The calibrated relation is K_b/e = i (delta_h/e)^j. It is the orientation
    consistent with the reported j values (about 0.2--0.32), the original
    calibration scripts, and positive discharge derivatives with respect to both
    opening and head difference.
    """

    def __init__(self, coefficients: HydraulicCoefficients, eps: float = 1.0e-8) -> None:
        super().__init__()
        self.coefficients = coefficients
        self.eps = eps

    def representative_discharge(self, opening_m: Tensor, delta_head_m: Tensor) -> Tensor:
        e = opening_m.clamp_min(self.eps)
        head = delta_head_m.clamp_min(self.eps)
        c = self.coefficients
        hydraulic_length = e * c.i * torch.pow(head / e, c.j)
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
    """Fit log10(K_b/e) = j log10(delta_h/e) + log10(i)."""
    q = np.asarray(total_discharge, dtype=float) / float(gate_count)
    e = np.asarray(opening_m, dtype=float)
    head = np.asarray(delta_head_m, dtype=float)
    valid = np.isfinite(q) & np.isfinite(e) & np.isfinite(head) & (q > 0) & (e > 0) & (head > 0)
    if valid.sum() < 3:
        raise ValueError("At least three positive, finite training records are required")
    q, e, head = q[valid], e[valid], head[valid]
    k_b = np.power(q, 2.0 / 3.0) * np.power(gate_width_m, -2.0 / 3.0) * np.power(gravity, -1.0 / 3.0)
    x = np.log10(head / e)
    y = np.log10(k_b / e)
    j, log10_i = np.polyfit(x, y, 1)
    predicted = j * x + log10_i
    residual = np.square(y - predicted).sum()
    total = np.square(y - y.mean()).sum()
    r_squared = 1.0 - residual / total if total > 0 else 1.0
    return {
        "j": float(j),
        "log10_i": float(log10_i),
        "i": float(10.0 ** log10_i),
        "r_squared": float(r_squared),
        "records_used": int(valid.sum()),
    }
