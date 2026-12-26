import unittest

import torch

from pgmtsf.config import (
    DataConfig,
    ExperimentConfig,
    LossConfig,
    ModelConfig,
    PhysicsConfig,
    TrainingConfig,
)
from pgmtsf.model import PGMTSF
from pgmtsf.trainer import AlternatingTrainer


class AlternatingTrainerTest(unittest.TestCase):
    def test_one_alternating_step(self):
        model_config = ModelConfig(
            input_dim=5,
            sequence_length=16,
            prediction_length=4,
            target_index=-1,
            patch_lengths=[2, 4, 8, 16],
            d_model=16,
            attention_heads=4,
            dropout=0.0,
            flow_blocks=2,
            flow_hidden_dim=16,
        )
        config = ExperimentConfig(
            station="SYNTHETIC",
            model=model_config,
            physics=PhysicsConfig(
                gate_width_m=6.7,
                gate_count=4,
                j=0.2045,
                log10_i=0.00025674,
                gate_scale_to_m=0.001,
                maximum_gate_opening=2000.0,
            ),
            loss=LossConfig(distribution_weight=0.05, physics_weight=0.5),
            training=TrainingConfig(
                batch_size=2,
                epochs=1,
                forecast_learning_rate=1.0e-4,
                transformation_learning_rate=5.0e-5,
            ),
            data=DataConfig(
                feature_columns=["zq", "zh", "q", "e1", "e2"],
                target_column="e2",
                upstream_level_column="zq",
                downstream_level_column="zh",
                gate_opening_columns=["e1", "e2"],
            ),
        )
        config.validate()
        model = PGMTSF(model_config)
        trainer = AlternatingTrainer(model, config, torch.device("cpu"))
        history = torch.randn(2, 16, 5)
        history[:, :, -1] = 500.0 + 20.0 * torch.randn(2, 16)
        batch = {
            "history": history,
            "target": 500.0 + 10.0 * torch.randn(2, 4),
            "delta_head": 1.0 + torch.rand(2, 4),
            "gate_openings": 500.0 + 10.0 * torch.randn(2, 4, 2),
        }
        metrics = trainer.train_step(batch)
        self.assertIn("joint_total", metrics)
        self.assertTrue(all(torch.isfinite(torch.tensor(value)) for value in metrics.values()))


if __name__ == "__main__":
    unittest.main()
