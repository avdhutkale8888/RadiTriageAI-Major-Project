import unittest

import torch

from backend.api.ensemble import WEIGHTS, CHEXPERT_LABELS


class EnsembleSafetyTests(unittest.TestCase):
    def test_optimized_weights_sum_to_one(self):
        self.assertEqual(
            WEIGHTS,
            {
                "efficientnet_b0": 0.50,
                "resnet50": 0.15,
                "densenet121": 0.35,
            },
        )
        self.assertAlmostEqual(sum(WEIGHTS.values()), 1.0)

    def test_weighted_probability_average(self):
        # Synthetic scores only: no real X-rays or model checkpoints.
        scores = {
            "resnet50": torch.full((14,), 0.2),
            "densenet121": torch.full((14,), 0.4),
            "efficientnet_b0": torch.full((14,), 0.8),
        }

        combined = sum(
            WEIGHTS[name] * values
            for name, values in scores.items()
        )

        expected = (
            0.15 * 0.2
            + 0.35 * 0.4
            + 0.50 * 0.8
        )

        self.assertEqual(tuple(combined.shape), (14,))
        self.assertTrue(
            torch.allclose(
                combined,
                torch.full((14,), expected),
            )
        )
        self.assertAlmostEqual(expected, 0.57)

    def test_label_count(self):
        self.assertEqual(len(CHEXPERT_LABELS), 14)


if __name__ == "__main__":
    unittest.main(verbosity=2)
