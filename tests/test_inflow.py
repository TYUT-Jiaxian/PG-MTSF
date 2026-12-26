import unittest

import torch

from pgmtsf.inflow import INFlow


class INFlowTest(unittest.TestCase):
    def test_round_trip_and_logdet(self):
        torch.manual_seed(7)
        flow = INFlow(channels=5, blocks=3, hidden_dim=16)
        x = torch.randn(4, 12, 5)
        z, context, logdet = flow(x)
        restored = flow.inverse(z, context)
        self.assertEqual(tuple(logdet.shape), (4,))
        self.assertTrue(torch.allclose(restored, x, atol=2.0e-5, rtol=2.0e-5))


if __name__ == "__main__":
    unittest.main()
