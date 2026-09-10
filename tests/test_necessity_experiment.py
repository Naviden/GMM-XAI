from __future__ import annotations

import unittest

import numpy as np

from gmm_xai.necessity_experiment import (
    _bootstrap_mean_interval,
    _evaluate_reference_pool,
)


class NecessityExperimentTest(unittest.TestCase):
    def test_reference_pool_recovers_separated_query_classes(self) -> None:
        class_metrics, profiles, query_metrics = _evaluate_reference_pool(
            method="empirical",
            seed=-1,
            pools={
                0: np.array([[0.0, 0.0], [0.1, 0.1]]),
                1: np.array([[0.9, 0.9], [1.0, 1.0]]),
            },
            queries=np.array([[0.05, 0.05], [0.95, 0.95]]),
            query_indices=[10, 11],
            query_predictions=np.array(["a", "b"]),
            id_to_class={0: "a", 1: "b"},
            feature_names=["x", "y"],
            weights=np.array([0.5, 0.5]),
            neighbors_per_class=1,
        )

        self.assertEqual(len(class_metrics), 4)
        self.assertEqual(len(profiles), 8)
        self.assertTrue(query_metrics["recovers_model_prediction"].all())

    def test_bootstrap_interval_is_deterministic(self) -> None:
        values = np.array([-0.1, 0.0, 0.1, 0.2])
        first = _bootstrap_mean_interval(values, repeats=200, random_state=42)
        second = _bootstrap_mean_interval(values, repeats=200, random_state=42)
        self.assertEqual(first, second)
        self.assertLessEqual(first[0], values.mean())
        self.assertGreaterEqual(first[1], values.mean())


if __name__ == "__main__":
    unittest.main()
