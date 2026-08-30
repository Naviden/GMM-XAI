from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from gmm_xai import MclustBackend


class MclustBackendTest(unittest.TestCase):
    def test_backend_fits_every_class_and_returns_diagnostics(self) -> None:
        rng = np.random.default_rng(42)
        left = rng.normal(loc=(-1.0, -0.5), scale=(0.2, 0.3), size=(40, 2))
        right = rng.normal(loc=(1.0, 0.7), scale=(0.25, 0.2), size=(40, 2))
        frame = pd.DataFrame(np.vstack([left, right]), columns=["first", "second"])
        frame["class_id"] = np.repeat([0, 1], 40)

        backend = MclustBackend(timeout_seconds=120)
        self.assertIn("mclust", backend.check_available())
        result = backend.fit_sample(
            frame,
            sample_size_per_class=40,
            max_components=3,
            random_state=42,
        )

        self.assertEqual(set(result.samples["class_id"]), {0, 1})
        self.assertEqual(result.samples.groupby("class_id").size().to_dict(), {0: 40, 1: 40})
        self.assertEqual(set(result.components["feature"]), {"first", "second"})
        self.assertEqual(set(result.model_selection["class_id"]), {0, 1})
        self.assertTrue(np.isfinite(result.model_selection["bic"]).all())
        self.assertTrue((result.model_selection["selected_components"] >= 1).all())
        self.assertGreater(result.elapsed_seconds, 0)


if __name__ == "__main__":
    unittest.main()
