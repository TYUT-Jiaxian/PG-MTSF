import unittest

import numpy as np
import torch

from pgmtsf.physics import (
    HydraulicCoefficients,
    HydraulicPrior,
    calibrate_hydraulic_relation,
)


class HydraulicPriorTest(unittest.TestCase):
    def test_calibration_recovers_coefficients(self):
        j = 0.24
        log10_i = 0.03
        width = 6.7
        gates = 4
        opening = np.linspace(0.15, 1.25, 100)
        head = np.linspace(0.4, 3.2, 100)
        i = 10.0 ** log10_i
        dimensionless_k = np.power((head / opening) / i, 1.0 / j)
        length = opening * dimensionless_k
        representative_q = width * np.sqrt(9.81 * np.power(length, 3))
        result = calibrate_hydraulic_relation(
            total_discharge=representative_q * gates,
            opening_m=opening,
            delta_head_m=head,
            gate_width_m=width,
            gate_count=gates,
        )
        self.assertAlmostEqual(result["j"], j, places=10)
        self.assertAlmostEqual(result["log10_i"], log10_i, places=10)
        self.assertAlmostEqual(result["r_squared"], 1.0, places=10)
        self.assertEqual(result["regression_x"], "log10(K_b/e)")
        self.assertEqual(result["regression_y"], "log10(delta_h/e)")

    def test_discharge_matches_manuscript_equation(self):
        prior = HydraulicPrior(
            HydraulicCoefficients(6.7, 4, j=0.2045, log10_i=0.00025674)
        )
        opening = torch.tensor([0.2, 0.4, 0.8], requires_grad=True)
        head = torch.tensor([0.5, 1.0, 2.0], requires_grad=True)
        discharge = prior.representative_discharge(opening, head)
        i = 10.0 ** 0.00025674
        expected = 6.7 * torch.sqrt(
            9.81 * (opening * torch.pow((head / opening) / i, 1.0 / 0.2045)).pow(3)
        )
        torch.testing.assert_close(discharge, expected)


if __name__ == "__main__":
    unittest.main()
