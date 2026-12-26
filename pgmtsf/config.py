from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml


@dataclass
class ModelConfig:
    input_dim: int
    sequence_length: int = 96
    prediction_length: int = 8
    target_index: int = -1
    patch_lengths: List[int] = field(default_factory=lambda: [8, 16, 24, 48])
    d_model: int = 128
    temporal_layers: int = 1
    variable_layers: int = 1
    attention_heads: int = 4
    dropout: float = 0.4
    flow_blocks: int = 8
    flow_hidden_dim: int = 128


@dataclass
class PhysicsConfig:
    gate_width_m: float
    gate_count: int
    j: float
    log10_i: float
    gate_scale_to_m: float = 0.001
    maximum_gate_opening: Optional[float] = None
    gravity: float = 9.81
    bound_weight: float = 0.1
    monotonic_weight: float = 0.1


@dataclass
class LossConfig:
    distribution_weight: float = 0.05
    physics_weight: float = 0.5


@dataclass
class TrainingConfig:
    batch_size: int = 32
    epochs: int = 20
    forecast_learning_rate: float = 1.0e-4
    transformation_learning_rate: float = 5.0e-5
    weight_decay: float = 1.0e-5
    patience: int = 3
    seed: int = 2026


@dataclass
class DataConfig:
    csv_path: Optional[str] = None
    timestamp_column: Optional[str] = None
    feature_columns: List[str] = field(default_factory=list)
    target_column: str = "gate_opening"
    upstream_level_column: str = "upstream_level"
    downstream_level_column: str = "downstream_level"
    discharge_column: Optional[str] = "total_discharge"
    gate_opening_columns: List[str] = field(default_factory=list)
    train_fraction: float = 0.7
    validation_fraction: float = 0.2


@dataclass
class ExperimentConfig:
    station: str
    model: ModelConfig
    physics: PhysicsConfig
    loss: LossConfig = field(default_factory=LossConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    data: DataConfig = field(default_factory=DataConfig)

    def validate(
        self, require_data_path: bool = False, require_maximum_opening: bool = True
    ) -> None:
        if self.model.input_dim != len(self.data.feature_columns):
            raise ValueError("model.input_dim must equal len(data.feature_columns)")
        if self.data.target_column not in self.data.feature_columns:
            raise ValueError("data.target_column must be included in feature_columns")
        if not self.data.gate_opening_columns:
            raise ValueError("data.gate_opening_columns must list every operating gate")
        if self.data.target_column not in self.data.gate_opening_columns:
            raise ValueError("target_column must be included in gate_opening_columns")
        target_index = self.model.target_index % self.model.input_dim
        actual_index = self.data.feature_columns.index(self.data.target_column)
        if target_index != actual_index:
            raise ValueError(
                f"model.target_index resolves to {target_index}, but target column is at {actual_index}"
            )
        if require_maximum_opening and self.physics.maximum_gate_opening is None:
            raise ValueError(
                "physics.maximum_gate_opening must be set to the station's design limit "
                "in the same unit as the target column"
            )
        if not (0.0 < self.physics.j < 1.0):
            raise ValueError("physics.j must be between 0 and 1 for the calibrated monotone prior")
        if require_data_path and not self.data.csv_path:
            raise ValueError("A private CSV path must be supplied at runtime")
        if self.data.train_fraction + self.data.validation_fraction >= 1.0:
            raise ValueError("train_fraction + validation_fraction must be less than 1")


def _construct(cls, values: Dict[str, Any]):
    return cls(**values)


def load_config(
    path: str | Path,
    require_data_path: bool = False,
    require_maximum_opening: bool = True,
) -> ExperimentConfig:
    with Path(path).open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    config = ExperimentConfig(
        station=raw["station"],
        model=_construct(ModelConfig, raw["model"]),
        physics=_construct(PhysicsConfig, raw["physics"]),
        loss=_construct(LossConfig, raw.get("loss", {})),
        training=_construct(TrainingConfig, raw.get("training", {})),
        data=_construct(DataConfig, raw.get("data", {})),
    )
    config.validate(
        require_data_path=require_data_path,
        require_maximum_opening=require_maximum_opening,
    )
    return config
