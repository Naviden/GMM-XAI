from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from gmm_xai import GMMExplainer


class GMMExplainerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        data = load_iris(as_frame=True)
        cls.X_train, cls.X_test, cls.y_train, cls.y_test = train_test_split(
            data.data,
            data.target,
            test_size=0.25,
            stratify=data.target,
            random_state=42,
        )
        cls.model = RandomForestClassifier(
            n_estimators=80, random_state=42, n_jobs=1
        ).fit(cls.X_train, cls.y_train)
        cls.explainer = GMMExplainer(
            cls.model,
            sample_size_per_class=60,
            max_components=3,
            random_state=42,
            importance_repeats=2,
        ).fit(
            cls.X_train,
            X_evaluation=cls.X_test,
            y_evaluation=cls.y_test,
        )

    def test_global_explanation_is_complete_and_finite(self) -> None:
        explanation = self.explainer.explain_global()
        expected = len(self.explainer.classes_) * self.X_train.shape[1]
        self.assertEqual(len(explanation), expected)
        self.assertTrue(
            np.isfinite(
                explanation[
                    ["lower_normalized", "median_normalized", "upper_normalized"]
                ].to_numpy()
            ).all()
        )
        self.assertTrue((explanation["lower_normalized"] >= 0).all())
        self.assertTrue((explanation["upper_normalized"] <= 1).all())

    def test_local_explanation_aligns_features_and_classes(self) -> None:
        local = self.explainer.explain_local(
            self.X_test.iloc[[0]], neighbors_per_class=15
        )
        self.assertEqual(set(local.distances["class_label"]), set(self.model.classes_))
        self.assertEqual(
            set(local.contributions["feature"]), set(self.X_train.columns)
        )
        self.assertTrue(np.isfinite(local.distances["profile_distance"]).all())
        shares = local.contributions.groupby("class_id")[
            "share_of_squared_distance"
        ].sum()
        self.assertTrue(np.allclose(shares.to_numpy(), 1.0))

    def test_visualizations_render_to_nonempty_pngs(self) -> None:
        local = self.explainer.explain_local(
            self.X_test.iloc[[0]], neighbors_per_class=15
        )
        with tempfile.TemporaryDirectory() as tmp:
            global_path = Path(tmp) / "global.png"
            local_path = Path(tmp) / "local.png"
            global_figure, global_axis = self.explainer.plot_global(global_path)
            local_figure, local_axis = self.explainer.plot_local(local, local_path)
            self.assertGreater(global_path.stat().st_size, 10_000)
            self.assertGreater(local_path.stat().st_size, 10_000)
            self.assertTrue(
                set(self.X_train.columns).issubset(
                    {label.get_text() for label in global_axis.texts}
                )
            )
            self.assertTrue(
                set(self.X_train.columns).issubset(
                    {label.get_text() for label in local_axis.texts}
                )
            )

            # The legacy notebook reordered class samples by importance but
            # accidentally left the query in raw column order. Keep this
            # explicit assertion so every yellow point stays attached to the
            # feature named on its row.
            query_line = next(
                line for line in local_axis.lines if line.get_label() == "Query"
            )
            feature_order = self.explainer._feature_order()
            self.assertTrue(
                np.allclose(
                    query_line.get_xdata(),
                    local.query_normalized.loc[feature_order].to_numpy(),
                )
            )
            for axis in (global_axis, local_axis):
                for line in axis.lines:
                    if line.get_label() == "Query":
                        continue
                    x_values = np.asarray(line.get_xdata(), dtype=float)
                    self.assertTrue((x_values >= 0.0).all())
                    self.assertTrue((x_values <= 1.0).all())
            for figure, axis in (
                (global_figure, global_axis),
                (local_figure, local_axis),
            ):
                renderer = figure.canvas.get_renderer()
                width = figure.bbox.width
                for artist in axis.texts:
                    bounds = artist.get_window_extent(renderer)
                    self.assertGreaterEqual(bounds.x0, 0)
                    self.assertLessEqual(bounds.x1, width)
            plt.close(global_figure)
            plt.close(local_figure)

    def test_rejects_non_numeric_background(self) -> None:
        bad = self.X_train.copy()
        bad["category"] = "value"
        with self.assertRaisesRegex(TypeError, "numeric features only"):
            GMMExplainer(self.model).fit(bad)


if __name__ == "__main__":
    unittest.main()
