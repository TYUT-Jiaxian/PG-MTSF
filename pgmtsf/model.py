from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .config import ModelConfig
from .inflow import INFlow


@dataclass
class ForecastOutput:
    prediction: Tensor
    latent_history: Tensor
    latent_future: Tensor
    logdet: Tensor


class PatchConv1d(nn.Module):
    def __init__(
        self, out_channels: int, kernel_size: int, stride: int, right_padding: int
    ) -> None:
        super().__init__()
        self.right_padding = right_padding
        self.conv = nn.Conv1d(
            1, out_channels, kernel_size=kernel_size, stride=stride
        )

    def forward(self, x: Tensor) -> Tensor:
        if self.right_padding:
            x = F.pad(x, (0, self.right_padding), mode="replicate")
        return self.conv(x)


class MultiTimeScaleEncoder(nn.Module):
    def __init__(
        self,
        patch_lengths: Sequence[int],
        sequence_length: int,
        d_model: int,
        token_count: int,
        attention_heads: int,
        temporal_layers: int,
        variable_layers: int,
        dropout: float,
    ) -> None:
        super().__init__()
        if d_model % len(patch_lengths) != 0:
            raise ValueError("d_model must be divisible by the number of patch scales")
        scale_dim = d_model // len(patch_lengths)
        if any(patch > sequence_length for patch in patch_lengths):
            raise ValueError("Every patch length must be <= sequence_length")
        branches = []
        for patch in patch_lengths:
            stride = max(
                1, math.ceil((sequence_length - patch) / max(1, token_count - 1))
            )
            right_padding = max(
                0, (token_count - 1) * stride + patch - sequence_length
            )
            branches.append(
                PatchConv1d(scale_dim, patch, stride, right_padding)
            )
        self.branches = nn.ModuleList(branches)
        self.position = nn.Parameter(torch.zeros(1, token_count, d_model))

        temporal_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=attention_heads,
            dim_feedforward=4 * d_model,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        variable_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=attention_heads,
            dim_feedforward=4 * d_model,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.temporal_attention = nn.TransformerEncoder(temporal_layer, temporal_layers)
        self.variable_attention = nn.TransformerEncoder(variable_layer, variable_layers)
        self.temporal_norm = nn.LayerNorm(d_model)
        self.variable_norm = nn.LayerNorm(d_model)

    def forward(self, z: Tensor) -> Tensor:
        batch, _, variables = z.shape
        channel_series = z.permute(0, 2, 1).reshape(batch * variables, 1, -1)
        scales = [branch(channel_series) for branch in self.branches]
        tokens = torch.cat(scales, dim=1).transpose(1, 2)
        tokens = self.temporal_attention(tokens + self.position)
        variable_embeddings = self.temporal_norm(tokens).mean(dim=1)
        variable_embeddings = variable_embeddings.view(batch, variables, -1)
        variable_embeddings = self.variable_attention(variable_embeddings)
        return self.variable_norm(variable_embeddings)


class PGMTSF(nn.Module):
    """Paper-aligned PG-MTSF model.

    The target latent forecast is produced from average-pooled variable embeddings,
    as described in the manuscript. Auxiliary latent channels are forecast solely so
    the multivariate affine flow can be inverted exactly.
    """

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.target_index = config.target_index % config.input_dim
        self.flow = INFlow(
            channels=config.input_dim,
            blocks=config.flow_blocks,
            hidden_dim=config.flow_hidden_dim,
        )
        token_count = max(4, config.sequence_length // min(config.patch_lengths))
        self.encoder = MultiTimeScaleEncoder(
            patch_lengths=config.patch_lengths,
            sequence_length=config.sequence_length,
            d_model=config.d_model,
            token_count=token_count,
            attention_heads=config.attention_heads,
            temporal_layers=config.temporal_layers,
            variable_layers=config.variable_layers,
            dropout=config.dropout,
        )
        self.target_head = nn.Linear(config.d_model, config.prediction_length)
        self.auxiliary_head = nn.Linear(config.d_model, config.prediction_length)

    def forecast_parameters(self):
        for name, parameter in self.named_parameters():
            if not name.startswith("flow."):
                yield parameter

    def transformation_parameters(self):
        yield from self.flow.parameters()

    def forward(self, x: Tensor) -> ForecastOutput:
        expected = (self.config.sequence_length, self.config.input_dim)
        if tuple(x.shape[1:]) != expected:
            raise ValueError(f"Expected input [batch, {expected[0]}, {expected[1]}], got {tuple(x.shape)}")

        latent_history, context, logdet = self.flow(x)
        embeddings = self.encoder(latent_history)

        auxiliary = self.auxiliary_head(embeddings).permute(0, 2, 1).contiguous()
        pooled = embeddings.mean(dim=1)
        target_latent = self.target_head(pooled)
        latent_future = auxiliary.clone()
        latent_future[:, :, self.target_index] = target_latent

        reconstructed = self.flow.inverse(latent_future, context)
        prediction = reconstructed[:, :, self.target_index]
        return ForecastOutput(
            prediction=prediction,
            latent_history=latent_history,
            latent_future=latent_future,
            logdet=logdet,
        )
