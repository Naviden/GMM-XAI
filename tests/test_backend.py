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
        self.assertEqual(set(result.model_selection["component_mode"]), {"bic_selected"})
        self.assertGreater(result.elapsed_seconds, 0)

    def test_backend_can_hold_component_count_fixed(self) -> None:
        rng = np.random.default_rng(7)
        frame = pd.DataFrame(
            rng.normal(size=(60, 3)),
            columns=["first", "second", "third"],
        )
        frame["class_id"] = np.repeat([0, 1], 30)

        result = MclustBackend(timeout_seconds=120).fit_sample(
            frame,
            sample_size_per_class=30,
            max_components=4,
            fixed_components=2,
            random_state=7,
        )

        self.assertEqual(set(result.model_selection["selected_components"]), {2})
        self.assertEqual(set(result.model_selection["component_mode"]), {"fixed"})
        self.assertEqual(set(result.model_selection["component_candidates"]), {2})


if __name__ == "__main__":
    unittest.main()
