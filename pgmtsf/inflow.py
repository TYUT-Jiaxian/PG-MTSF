from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import torch
from torch import Tensor, nn


@dataclass
class FlowContext:
    mean: Tensor
    std: Tensor


class ParameterizedInstanceNorm(nn.Module):
    """Invertible instance normalization used once before coupling layers."""

    def __init__(self, channels: int, eps: float = 1.0e-5) -> None:
        super().__init__()
        self.eps = eps
        self.gamma = nn.Parameter(torch.ones(1, 1, channels))
        self.beta = nn.Parameter(torch.zeros(1, 1, channels))

    def forward(self, x: Tensor) -> Tuple[Tensor, FlowContext, Tensor]:
        mean = x.mean(dim=1, keepdim=True)
        std = torch.sqrt(x.var(dim=1, keepdim=True, unbiased=False) + self.eps)
        normalized = (x - mean) / std
        z = normalized * self.gamma + self.beta
        time_steps = x.size(1)
        logdet = time_steps * (
            torch.log(self.gamma.abs() + self.eps) - torch.log(std)
        ).sum(dim=(1, 2))
        return z, FlowContext(mean=mean, std=std), logdet

    def inverse(self, z: Tensor, context: FlowContext) -> Tensor:
        sign = torch.where(self.gamma >= 0, 1.0, -1.0)
        safe_gamma = sign * self.gamma.abs().clamp_min(self.eps)
        normalized = (z - self.beta) / safe_gamma
        return normalized * context.std + context.mean


class AffineCoupling(nn.Module):
    def __init__(self, channels: int, hidden_dim: int, scale_limit: float = 1.5) -> None:
        super().__init__()
        if channels < 2:
            raise ValueError("Affine coupling requires at least two variables")
        self.left_channels = channels // 2
        self.right_channels = channels - self.left_channels
        self.scale_limit = scale_limit

        def mlp() -> nn.Sequential:
            return nn.Sequential(
                nn.Linear(self.left_channels, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, self.right_channels),
            )

        self.scale_net = mlp()
        self.shift_net = mlp()

    def forward(self, x: Tensor) -> Tuple[Tensor, Tensor]:
        left, right = torch.split(
            x, [self.left_channels, self.right_channels], dim=-1
        )
        log_scale = self.scale_limit * torch.tanh(self.scale_net(left))
        shift = self.shift_net(left)
        transformed = right * torch.exp(log_scale) + shift
        y = torch.cat([left, transformed], dim=-1)
        return y, log_scale.sum(dim=(1, 2))

    def inverse(self, y: Tensor) -> Tensor:
        left, transformed = torch.split(
            y, [self.left_channels, self.right_channels], dim=-1
        )
        log_scale = self.scale_limit * torch.tanh(self.scale_net(left))
        shift = self.shift_net(left)
        right = (transformed - shift) * torch.exp(-log_scale)
        return torch.cat([left, right], dim=-1)


class INFlow(nn.Module):
    """Parameterized normalization followed by reversible affine couplings."""

    def __init__(self, channels: int, blocks: int = 8, hidden_dim: int = 128) -> None:
        super().__init__()
        self.normalization = ParameterizedInstanceNorm(channels)
        self.couplings = nn.ModuleList(
            [AffineCoupling(channels, hidden_dim) for _ in range(blocks)]
        )

    @staticmethod
    def _permute(x: Tensor) -> Tensor:
        return torch.flip(x, dims=(-1,))

    def forward(self, x: Tensor) -> Tuple[Tensor, FlowContext, Tensor]:
        z, context, logdet = self.normalization(x)
        for coupling in self.couplings:
            z, block_logdet = coupling(z)
            z = self._permute(z)
            logdet = logdet + block_logdet
        return z, context, logdet

    def inverse(self, z: Tensor, context: FlowContext) -> Tensor:
        x = z
        for coupling in reversed(self.couplings):
            x = self._permute(x)
            x = coupling.inverse(x)
        return self.normalization.inverse(x, context)
