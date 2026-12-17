import unittest
import numpy as np
from strokeperturb.experimental import (
    cross_animal_reliability, target_kernel_predict, subclass_tilt,
    fit_shared_response_weights,
)


class ExperimentalTests(unittest.TestCase):
    def test_components(self):
        y = np.array([[1., 2.], [1., 2.], [-1., -2.], [-1., -2.]])
        target = np.array(["A", "A", "B", "B"])
        gate = cross_animal_reliability(y, target)
        self.assertTrue(np.all((gate > 0) & (gate <= 1)))
        k = np.eye(4)
        pred = target_kernel_predict(k, k[:2], y, target)
        self.assertEqual(pred.shape, (2, 2))
        a, b = subclass_tilt(y, np.ones(4), [0, 1, -1])
        self.assertEqual(a.shape, (3, 2))
        self.assertEqual(b.shape, (3, 2))
        weights = fit_shared_response_weights(y[:, None, :], y, target)
        self.assertEqual(weights.shape, (1,))


if __name__ == "__main__":
    unittest.main()
