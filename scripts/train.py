from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from pgmtsf.config import load_config
from pgmtsf.data import build_datasets, build_loaders, read_private_csv
from pgmtsf.model import PGMTSF
from pgmtsf.trainer import AlternatingTrainer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train PG-MTSF on a local private CSV")
    parser.add_argument("--config", required=True, help="Station YAML configuration")
    parser.add_argument(
        "--data",
        required=True,
        help="Local path to the private CSV. The path is not saved in checkpoints.",
    )
    parser.add_argument("--output", default="outputs/run", help="Ignored local output directory")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--num-workers", type=int, default=0)
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    config.data.csv_path = args.data
    config.validate(require_data_path=True)
    set_seed(config.training.seed)

    frame = read_private_csv(config.data)
    datasets = build_datasets(frame, config.data, config.model)
    loaders = build_loaders(
        datasets, config.training.batch_size, num_workers=args.num_workers
    )
    del frame

    model = PGMTSF(config.model)
    trainer = AlternatingTrainer(model, config, torch.device(args.device))
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    best_mse = float("inf")
    stale_epochs = 0
    history = []
    for epoch in range(1, config.training.epochs + 1):
        totals = []
        for batch in loaders["train"]:
            totals.append(trainer.train_step(batch))
        validation = trainer.evaluate(loaders["validation"])
        train_joint = sum(item["joint_total"] for item in totals) / len(totals)
        record = {"epoch": epoch, "train_joint": train_joint, **validation}
        history.append(record)
        print(json.dumps(record, ensure_ascii=False))

        if validation["mse"] < best_mse:
            best_mse = validation["mse"]
            stale_epochs = 0
            trainer.save_checkpoint(output / "best.pt", epoch, validation)
        else:
            stale_epochs += 1
            if stale_epochs >= config.training.patience:
                break

    checkpoint = torch.load(output / "best.pt", map_location=args.device, weights_only=False)
    model.load_state_dict(checkpoint["model_state"])
    test_metrics = trainer.evaluate(loaders["test"])
    summary = {
        "station": config.station,
        "best_epoch": checkpoint["epoch"],
        "validation": checkpoint["metrics"],
        "test": test_metrics,
        "history": history,
    }
    (output / "metrics.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps({"test": test_metrics}, ensure_ascii=False))


if __name__ == "__main__":
    main()
