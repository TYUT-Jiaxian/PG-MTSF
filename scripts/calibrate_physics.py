from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from pgmtsf.config import load_config
from pgmtsf.data import read_private_csv
from pgmtsf.physics import calibrate_hydraulic_relation


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Calibrate the station hydraulic prior using only the training split"
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--data", required=True, help="Local private CSV path")
    parser.add_argument(
        "--output",
        default=None,
        help="Optional JSON result path. Raw observations are never written.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config, require_maximum_opening=False)
    config.data.csv_path = args.data
    frame = read_private_csv(config.data)
    train_stop = int(len(frame) * config.data.train_fraction)
    train = frame.iloc[:train_stop]
    # Section 3.2 uses the selected prediction target as the representative gate.
    opening_m = (
        train[config.data.target_column].to_numpy(dtype=float)
        * config.physics.gate_scale_to_m
    )
    delta_head = (
        train[config.data.upstream_level_column].to_numpy(dtype=float)
        - train[config.data.downstream_level_column].to_numpy(dtype=float)
    )
    result = calibrate_hydraulic_relation(
        total_discharge=train[config.data.discharge_column].to_numpy(dtype=float),
        opening_m=opening_m,
        delta_head_m=delta_head,
        gate_width_m=config.physics.gate_width_m,
        gate_count=config.physics.gate_count,
        gravity=config.physics.gravity,
    )
    result["station"] = config.station
    result["calibration_split"] = "chronological training 70% only"
    text = json.dumps(result, indent=2, ensure_ascii=False)
    print(text)
    if args.output:
        Path(args.output).write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
