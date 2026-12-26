import unittest

import torch

from pgmtsf.config import ModelConfig
from pgmtsf.model import PGMTSF


class ModelTest(unittest.TestCase):
    def test_output_shape_and_backward(self):
        torch.manual_seed(11)
        config = ModelConfig(
            input_dim=5,
            sequence_length=16,
            prediction_length=4,
            target_index=-1,
            patch_lengths=[2, 4, 8, 16],
            d_model=16,
            temporal_layers=1,
            variable_layers=1,
            attention_heads=4,
            dropout=0.0,
            flow_blocks=2,
            flow_hidden_dim=16,
        )
        model = PGMTSF(config)
        output = model(torch.randn(3, 16, 5))
        self.assertEqual(tuple(output.prediction.shape), (3, 4))
        self.assertEqual(tuple(output.latent_history.shape), (3, 16, 5))
        self.assertEqual(tuple(output.latent_future.shape), (3, 4, 5))
        output.prediction.square().mean().backward()
        gradient_count = sum(
            parameter.grad is not None for parameter in model.parameters()
        )
        self.assertGreater(gradient_count, 0)


if __name__ == "__main__":
    unittest.main()
