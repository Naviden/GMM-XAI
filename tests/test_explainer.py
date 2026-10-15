from __future__ import annotations

from dataclasses import replace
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
from gmm_xai.backend import BackendResult


class _RecordingBackend:
    """Small deterministic backend double for explainer contract tests."""

    def __init__(self) -> None:
        self.calls: list[dict[str, int | None]] = []

    def fit_sample(
        self,
        data: pd.DataFrame,
        *,
        sample_size_per_class: int,
        max_components: int,
        fixed_components: int | None,
        random_state: int,
    ) -> BackendResult:
        self.calls.append(
            {
                "sample_size_per_class": sample_size_per_class,
                "max_components": max_components,
                "fixed_components": fixed_components,
                "random_state": random_state,
            }
        )
        feature_names = [column for column in data if column != "class_id"]
        selected_components = 1 if fixed_components is None else fixed_components
        sample_frames = []
        model_rows = []
        for class_id, class_frame in data.groupby("class_id", sort=True):
            repeated = class_frame.iloc[
                np.arange(sample_size_per_class) % len(class_frame)
            ][feature_names].reset_index(drop=True)
            repeated["class_id"] = int(class_id)
            repeated["component"] = (
                np.arange(sample_size_per_class) % selected_components
            ) + 1
            sample_frames.append(repeated)
            model_rows.append(
                {
                    "class_id": int(class_id),
                    "selected_components": selected_components,
                    "component_candidates": selected_components,
                    "component_mode": (
                        "bic_selected" if fixed_components is None else "fixed"
                    ),
                }
            )

        return BackendResult(
            samples=pd.concat(sample_frames, ignore_index=True),
            components=pd.DataFrame(),
            model_selection=pd.DataFrame(model_rows),
            elapsed_seconds=0.0,
            stdout="",
            stderr="",
        )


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

    def test_behavioral_importance_accepts_evaluation_without_labels(self) -> None:
        backend = _RecordingBackend()
        explainer = GMMExplainer(
            self.model,
            backend=backend,
            sample_size_per_class=20,
            max_components=2,
            random_state=17,
            importance_repeats=2,
            importance_mode="behavioral",
        ).fit(
            self.X_train,
            X_evaluation=self.X_test,
        )

        self.assertEqual(
            explainer.importance_source_,
            "label-free behavioral permutation importance",
        )
        self.assertEqual(list(explainer.feature_importance_.index), list(self.X_train))
        self.assertTrue(np.isfinite(explainer.feature_importance_).all())
        self.assertTrue((explainer.feature_importance_ >= 0.0).all())

    def test_importance_weights_are_finite_nonnegative_and_normalized(self) -> None:
        weights = self.explainer.importance_weights_

        self.assertEqual(list(weights.index), list(self.X_train))
        self.assertTrue(np.isfinite(weights).all())
        self.assertTrue((weights >= 0.0).all())
        self.assertAlmostEqual(float(weights.sum()), 1.0, places=12)

    def test_uniform_importance_mode_is_exactly_uniform(self) -> None:
        explainer = GMMExplainer(
            self.model,
            backend=_RecordingBackend(),
            sample_size_per_class=20,
            max_components=2,
            random_state=17,
            importance_mode="uniform",
        ).fit(self.X_train)

        expected = np.full(self.X_train.shape[1], 1.0 / self.X_train.shape[1])
        np.testing.assert_array_equal(
            explainer.importance_weights_.to_numpy(dtype=float),
            expected,
        )
        self.assertEqual(explainer.importance_source_, "uniform weighting")

    def test_fixed_components_are_passed_through_and_reported_as_fixed(self) -> None:
        backend = _RecordingBackend()
        explainer = GMMExplainer(
            self.model,
            backend=backend,
            sample_size_per_class=20,
            max_components=4,
            fixed_components=2,
            random_state=17,
            importance_mode="uniform",
        ).fit(self.X_train)

        self.assertEqual(backend.calls[0]["fixed_components"], 2)
        self.assertEqual(set(explainer.model_selection_["selected_components"]), {2})
        self.assertEqual(set(explainer.model_selection_["component_mode"]), {"fixed"})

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
        self.assertTrue(
            local.distances["similarity_percent"].between(0.0, 100.0).all()
        )
        profiles = local.profiles.set_index("class_id")
        for class_id in self.explainer.id_to_class_:
            expected = self.explainer._global_median_profile(
                class_id,
                self.explainer.feature_names_,
            )
            self.assertTrue(
                np.allclose(
                    profiles.loc[class_id, self.explainer.feature_names_],
                    expected,
                )
            )

        other_neighborhood_size = self.explainer.explain_local(
            self.X_test.iloc[[0]], neighbors_per_class=5
        )
        distance_columns = ["class_id", "profile_distance", "similarity_percent"]
        pd.testing.assert_frame_equal(
            local.distances[distance_columns].sort_values("class_id").reset_index(
                drop=True
            ),
            other_neighborhood_size.distances[distance_columns]
            .sort_values("class_id")
            .reset_index(drop=True),
        )

    def test_plain_fact_text_is_deterministic_and_non_probabilistic(self) -> None:
        local = self.explainer.explain_local(
            self.X_test.iloc[[0]], neighbors_per_class=15
        )
        local_text = self.explainer.explain_local_text(
            local,
            instance_label=42,
        )
        self.assertEqual(
            local_text,
            self.explainer.explain_local_text(local, instance_label=42),
        )
        self.assertIn("Instance 42", local_text)
        self.assertIn(str(local.predicted_class), local_text)
        self.assertIn("not prediction probabilities", local_text)

        global_text = self.explainer.explain_global_text()
        for class_label in self.model.classes_:
            self.assertIn(f"class {class_label}", global_text)
        self.assertIn("not a causal rule", global_text)

        disagreement_distances = local.distances.copy()
        predicted_mask = (
            disagreement_distances["class_label"] == local.predicted_class
        )
        disagreement_distances.loc[predicted_mask, "similarity_percent"] = 10.0
        disagreement_distances.loc[~predicted_mask, "similarity_percent"] = 90.0
        disagreement = replace(local, distances=disagreement_distances)
        disagreement_text = self.explainer.explain_local_text(disagreement)
        self.assertIn("an atypical profile", disagreement_text)
        self.assertIn("does not imply that the output should be", disagreement_text)
        self.assertNotIn("supported because", disagreement_text)

    def test_layperson_templates_avoid_unexplained_research_terms(self) -> None:
        query = self.X_test.iloc[[0]]
        local = self.explainer.explain_local(query, neighbors_per_class=15)
        contrastive = self.explainer.explain_contrastive(query)
        counterfactual = self.explainer.explain_counterfactual(
            query,
            target_class=contrastive.foil_class,
        )
        texts = [
            self.explainer.explain_global_text(audience="Layperson"),
            self.explainer.explain_local_text(
                local,
                instance_label=42,
                audience="Layperson",
            ),
            self.explainer.explain_contrastive_text(
                contrastive,
                instance_label=42,
                audience="Layperson",
            ),
            self.explainer.explain_counterfactual_text(
                counterfactual,
                instance_label=42,
                audience="Layperson",
            ),
        ]
        forbidden_terms = (
            "black-box",
            "causal",
            "class-conditional",
            "counterfactual",
            "euclidean",
            "finite search",
            "gmm",
            "global median",
            "normalized",
            "profile",
        )
        for text in texts:
            with self.subTest(text=text):
                lowered = text.casefold()
                for term in forbidden_terms:
                    self.assertNotIn(term, lowered)
        self.assertIn("typical pattern", texts[1])
        self.assertIn("Why", texts[2])
        self.assertIn("closest alternative", texts[3])

        local_figure, local_axis = self.explainer.plot_local(
            local,
            audience="Layperson",
        )
        plot_labels = [line.get_label() for line in local_axis.lines]
        self.assertIn("This case", plot_labels)
        self.assertFalse(any("Median" in label for label in plot_labels))
        self.assertNotIn("Query", plot_labels)
        plt.close(local_figure)

        with self.assertRaisesRegex(ValueError, "audience"):
            self.explainer.explain_local_text(local, audience="Expert")

    def test_contrastive_explanation_uses_fact_and_distinct_foil(self) -> None:
        query = self.X_test.iloc[[0]]
        explanation = self.explainer.explain_contrastive(query)

        self.assertEqual(explanation.fact_class, self.model.predict(query)[0])
        self.assertNotEqual(explanation.fact_class, explanation.foil_class)
        self.assertEqual(len(explanation.differences), self.X_train.shape[1])
        self.assertTrue(
            np.isfinite(
                explanation.differences[
                    ["contrastive_advantage", "absolute_advantage"]
                ].to_numpy()
            ).all()
        )
        text = self.explainer.explain_contrastive_text(
            explanation,
            instance_label=42,
        )
        self.assertIn("rather than", text)
        self.assertIn("not a causal explanation", text)

        with self.assertRaisesRegex(ValueError, "must differ"):
            self.explainer.explain_contrastive(
                query,
                foil_class=explanation.fact_class,
            )

    def test_counterfactual_attains_target_and_stays_in_domain(self) -> None:
        query = self.X_test.iloc[[0]]
        foil = self.explainer.explain_contrastive(query).foil_class
        explanation = self.explainer.explain_counterfactual(
            query,
            target_class=foil,
        )

        prediction = self.model.predict(explanation.counterfactual.to_frame().T)[0]
        self.assertEqual(prediction, foil)
        self.assertGreater(explanation.valid_candidate_count, 0)
        self.assertLessEqual(
            explanation.valid_candidate_count,
            explanation.candidate_count,
        )
        self.assertGreater(explanation.changed_features, 0)
        self.assertGreater(explanation.weighted_distance, 0.0)
        self.assertTrue(
            (explanation.counterfactual >= self.X_train.min()).all()
        )
        self.assertTrue(
            (explanation.counterfactual <= self.X_train.max()).all()
        )
        text = self.explainer.explain_counterfactual_text(
            explanation,
            instance_label=42,
        )
        self.assertIn("nearest valid GMM-guided counterfactual", text)
        self.assertIn("not a causal or actionable recommendation", text)

        with self.assertRaisesRegex(ValueError, "must differ"):
            self.explainer.explain_counterfactual(
                query,
                target_class=explanation.factual_class,
            )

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
            local_profiles = local.profiles.set_index("class_id")
            for class_id, class_label in self.explainer.id_to_class_.items():
                class_line = next(
                    line
                    for line in local_axis.lines
                    if line.get_label() == f"{class_label} Class Median"
                )
                self.assertTrue(
                    np.allclose(
                        class_line.get_xdata(),
                        local_profiles.loc[class_id, feature_order].to_numpy(
                            dtype=float
                        ),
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

    def test_counterfactual_and_contrastive_plots_render(self) -> None:
        query = self.X_test.iloc[[0]]
        contrastive = self.explainer.explain_contrastive(query)
        counterfactual = self.explainer.explain_counterfactual(
            query,
            target_class=contrastive.foil_class,
        )
        contrastive_figure, contrastive_axis = self.explainer.plot_contrastive(
            contrastive
        )
        counterfactual_figure, counterfactual_axis = (
            self.explainer.plot_counterfactual(counterfactual)
        )
        self.assertIn(
            "Query",
            [line.get_label() for line in contrastive_axis.lines],
        )
        counterfactual_labels = [
            line.get_label() for line in counterfactual_axis.lines
        ]
        self.assertIn("Factual query", counterfactual_labels)
        self.assertIn("Counterfactual", counterfactual_labels)
        plt.close(contrastive_figure)
        plt.close(counterfactual_figure)

    def test_rejects_non_numeric_background(self) -> None:
        bad = self.X_train.copy()
        bad["category"] = "value"
        with self.assertRaisesRegex(TypeError, "numeric features only"):
            GMMExplainer(self.model).fit(bad)


if __name__ == "__main__":
    unittest.main()
