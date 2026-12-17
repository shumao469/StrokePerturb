import unittest
import numpy as np
from strokeperturb.diagnostics import response_diagnostics


class DiagnosticsTests(unittest.TestCase):
    def test_mask_and_zero(self):
        y = np.array([[100., 2., 3.], [2., 100., 1.]])
        p = np.array([[0., 2., 3.], [2., 0., 1.]])
        axes = (["m1", "m2"], ["A", "B"], ["A", "B", "C"])
        result = response_diagnostics(y, p, *axes)
        self.assertAlmostEqual(result["median_cosine"], 1)
        self.assertAlmostEqual(result["median_rms_ratio_percent"], 100)
        zero = response_diagnostics(y, np.zeros_like(y), *axes)
        self.assertIsNone(zero["median_cosine"])
        self.assertEqual(zero["zero_prediction_rows"], 2)


if __name__ == "__main__":
    unittest.main()
