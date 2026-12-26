from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Tuple

import numpy as np
import pandas as pd
import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset

from .config import DataConfig, ModelConfig


class PrivateTimeSeriesDataset(Dataset):
    """Window a local dataframe without copying or serializing its source data."""

    def __init__(
        self,
        frame: pd.DataFrame,
        data_config: DataConfig,
        model_config: ModelConfig,
        start: int,
        stop: int,
    ) -> None:
        self.sequence_length = model_config.sequence_length
        self.prediction_length = model_config.prediction_length
        self.values = frame[data_config.feature_columns].to_numpy(dtype=np.float32, copy=True)
        self.target_index = data_config.feature_columns.index(data_config.target_column)
        self.gate_openings = frame[data_config.gate_opening_columns].to_numpy(
            dtype=np.float32, copy=True
        )
        upstream = frame[data_config.upstream_level_column].to_numpy(dtype=np.float32, copy=True)
        downstream = frame[data_config.downstream_level_column].to_numpy(dtype=np.float32, copy=True)
        self.delta_head = upstream - downstream

        last_start = stop - self.sequence_length - self.prediction_length
        self.starts = list(range(start, last_start + 1)) if last_start >= start else []
        if not self.starts:
            raise ValueError(
                f"Split [{start}, {stop}) is too short for sequence_length="
                f"{self.sequence_length} and prediction_length={self.prediction_length}"
            )

    def __len__(self) -> int:
        return len(self.starts)

    def __getitem__(self, index: int) -> Dict[str, Tensor]:
        start = self.starts[index]
        middle = start + self.sequence_length
        stop = middle + self.prediction_length
        return {
            "history": torch.from_numpy(self.values[start:middle]),
            "target": torch.from_numpy(self.values[middle:stop, self.target_index]),
            "delta_head": torch.from_numpy(self.delta_head[middle:stop]),
            "gate_openings": torch.from_numpy(self.gate_openings[middle:stop]),
        }


def read_private_csv(config: DataConfig) -> pd.DataFrame:
    if not config.csv_path:
        raise ValueError("data.csv_path is empty; pass the private path at runtime")
    path = Path(config.csv_path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Private CSV was not found: {path}")
    frame = pd.read_csv(path)
    required = set(config.feature_columns)
    required.update(
        [config.target_column, config.upstream_level_column, config.downstream_level_column]
    )
    required.update(config.gate_opening_columns)
    if config.discharge_column:
        required.add(config.discharge_column)
    if config.timestamp_column:
        required.add(config.timestamp_column)
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"CSV is missing required columns: {missing}")
    if config.timestamp_column:
        frame[config.timestamp_column] = pd.to_datetime(
            frame[config.timestamp_column], errors="raise"
        )
        frame = frame.sort_values(config.timestamp_column, kind="stable")
    numeric = sorted(required.difference([config.timestamp_column]))
    if frame[numeric].isna().any().any():
        bad = frame[numeric].columns[frame[numeric].isna().any()].tolist()
        raise ValueError(f"NaN values found in required columns: {bad}")
    return frame.reset_index(drop=True)


def build_datasets(
    frame: pd.DataFrame, data_config: DataConfig, model_config: ModelConfig
) -> Dict[str, PrivateTimeSeriesDataset]:
    count = len(frame)
    train_stop = int(count * data_config.train_fraction)
    validation_stop = int(
        count * (data_config.train_fraction + data_config.validation_fraction)
    )
    return {
        "train": PrivateTimeSeriesDataset(
            frame, data_config, model_config, 0, train_stop
        ),
        "validation": PrivateTimeSeriesDataset(
            frame, data_config, model_config, train_stop, validation_stop
        ),
        "test": PrivateTimeSeriesDataset(
            frame, data_config, model_config, validation_stop, count
        ),
    }


def build_loaders(
    datasets: Dict[str, Dataset], batch_size: int, num_workers: int = 0
) -> Dict[str, DataLoader]:
    return {
        name: DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=name == "train",
            num_workers=num_workers,
            drop_last=False,
        )
        for name, dataset in datasets.items()
    }
