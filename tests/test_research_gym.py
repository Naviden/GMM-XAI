from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from gmm_xai.research_gym import (
    BLACK_BOXES,
    DATASET_NAMES,
    EXPLANATION_AUDIENCES,
    GymExperimentConfig,
    SyntheticDatasetConfig,
    build_black_box,
    explain_black_box_decision,
    explain_with_lime,
    generate_synthetic_dataset,
    load_gym_dataset,
    run_gym_experiment,
)
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

from gmm_xai.animations import algorithm_animation_html


def _streamlit_image_count(app: object) -> int:
    """Support Streamlit's old ``imgs`` and current ``image`` test nodes."""

    for element_type in ("image", "imgs"):
        elements = app.get(element_type)
        if len(elements):
            return len(elements)
    return 0


class ResearchGymTest(unittest.TestCase):
    def test_gym_forces_thread_safe_matplotlib_backend(self) -> None:
        environment = os.environ.copy()
        environment.pop("MPLBACKEND", None)
        completed = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import gmm_xai.gym_app; import matplotlib; "
                    "print(matplotlib.get_backend())"
                ),
            ],
            check=True,
            capture_output=True,
            text=True,
            env=environment,
        )
        self.assertEqual(completed.stdout.strip().lower(), "agg")

    def test_mixed_numeric_dataset_is_reproducible(self) -> None:
        config = SyntheticDatasetConfig(
            n_samples=200,
            continuous_features=2,
            integer_features=1,
            binary_features=1,
            n_classes=3,
            random_state=7,
        )
        X_first, y_first, types_first = generate_synthetic_dataset(config)
        X_second, y_second, types_second = generate_synthetic_dataset(config)

        pd.testing.assert_frame_equal(X_first, X_second)
        pd.testing.assert_series_equal(y_first, y_second)
        self.assertEqual(types_first, types_second)
        self.assertEqual(
            types_first,
            {
                "continuous_1": "continuous",
                "continuous_2": "continuous",
                "integer_1": "integer",
                "binary_1": "binary",
            },
        )
        self.assertTrue(
            np.equal(X_first["integer_1"], np.rint(X_first["integer_1"])).all()
        )
        self.assertTrue(set(X_first["binary_1"]).issubset({0, 1}))

    def test_offline_benchmark_datasets_have_finite_numeric_schemas(self) -> None:
        expected_shapes = {
            "Rice (UCI)": (3_810, 7, 2),
            "Iris": (150, 4, 3),
            "Breast cancer Wisconsin": (569, 10, 2),
            "Wine": (178, 13, 3),
        }
        for dataset_name, (rows, columns, classes) in expected_shapes.items():
            with self.subTest(dataset=dataset_name):
                X, y, feature_types = load_gym_dataset(
                    SyntheticDatasetConfig(dataset_name=dataset_name)
                )
                self.assertEqual(X.shape, (rows, columns))
                self.assertEqual(y.nunique(), classes)
                self.assertTrue(np.isfinite(X.to_numpy(dtype=float)).all())
                self.assertEqual(set(feature_types.values()), {"continuous"})

    @patch("gmm_xai.research_gym.fetch_openml")
    def test_titanic_schema_is_numeric_domain_safe(self, mocked_fetch) -> None:
        mocked_fetch.return_value = SimpleNamespace(
            data=pd.DataFrame(
                {
                    "pclass": [1, 2, 3, 1],
                    "sex": ["female", "male", "female", "male"],
                    "age": [29.0, np.nan, 18.0, 40.0],
                    "sibsp": [0, 1, 0, 2],
                    "parch": [0, 0, 1, 0],
                    "fare": [100.0, 15.0, np.nan, 50.0],
                }
            ),
            target=pd.Series(["1", "0", "1", "0"]),
        )
        X, y, feature_types = load_gym_dataset(
            SyntheticDatasetConfig(dataset_name="Titanic (OpenML)")
        )

        self.assertFalse(X.isna().any().any())
        self.assertEqual(set(X["female"]), {0.0, 1.0})
        self.assertTrue(
            np.equal(X["passenger_class"], X["passenger_class"].round()).all()
        )
        self.assertEqual(set(y), {"Did not survive", "Survived"})
        self.assertEqual(feature_types["female"], "binary")
        self.assertEqual(len(DATASET_NAMES), 6)

    def test_iris_runs_through_the_complete_gmm_pipeline(self) -> None:
        result = run_gym_experiment(
            SyntheticDatasetConfig(dataset_name="Iris"),
            GymExperimentConfig(
                explanation_type="Global plain-fact",
                sample_size_per_class=30,
                max_components=2,
                random_state=5,
            ),
        )
        self.assertEqual(result.X.shape, (150, 4))
        self.assertEqual(set(result.y), {"setosa", "versicolor", "virginica"})
        self.assertFalse(result.global_summary.empty)

    def test_every_black_box_choice_trains_and_predicts(self) -> None:
        X, y, _ = generate_synthetic_dataset(
            SyntheticDatasetConfig(n_samples=160, random_state=11)
        )
        for name in BLACK_BOXES:
            with self.subTest(black_box=name):
                model = build_black_box(name, random_state=11).fit(X, y)
                self.assertEqual(len(model.predict(X.iloc[:10])), 10)
                decision = explain_black_box_decision(
                    model,
                    X.iloc[[0]],
                    model_name=name,
                )
                self.assertEqual(decision.predicted_class, model.predict(X.iloc[[0]])[0])
                self.assertFalse(decision.class_scores.empty)
                self.assertTrue(decision.text)
                layperson_decision = explain_black_box_decision(
                    model,
                    X.iloc[[0]],
                    model_name=name,
                    audience="Layperson",
                )
                self.assertTrue(layperson_decision.text)
                for term in (
                    "black-box",
                    "calibration",
                    "causal",
                    "kernel",
                    "standardized",
                    "support vector",
                    "surrogate",
                ):
                    self.assertNotIn(term, layperson_decision.text.casefold())
                technical_animation = algorithm_animation_html(
                    decision,
                    audience="Technical",
                    model=model,
                )
                layperson_animation = algorithm_animation_html(
                    layperson_decision,
                    audience="Layperson",
                    model=model,
                )
                self.assertIn("@keyframes", technical_animation)
                self.assertIn("@keyframes", layperson_animation)
                self.assertIn(str(decision.predicted_class), layperson_animation)
                self.assertIn("Pause motion", layperson_animation)
                for term in (
                    "bootstrap trees",
                    "class probabilities",
                    "coefficient",
                    "decision score",
                    "kernel boundary",
                    "standardized value",
                    "support vector",
                ):
                    self.assertNotIn(term, layperson_animation.casefold())

        self.assertEqual(EXPLANATION_AUDIENCES, ("Technical", "Layperson"))

    def test_random_forest_path_contributions_reconstruct_probability(self) -> None:
        X, y, _ = load_gym_dataset(SyntheticDatasetConfig(dataset_name="Iris"))
        X_train, X_test, y_train, _ = train_test_split(
            X,
            y,
            test_size=0.25,
            stratify=y,
            random_state=42,
        )
        model = build_black_box("Random forest", random_state=42).fit(
            X_train,
            y_train,
        )
        explanation = explain_black_box_decision(
            model,
            X_test.iloc[[27]],
            model_name="Random forest",
        )

        reconstructed = explanation.baseline_probability + float(
            explanation.feature_evidence["probability_contribution"].sum()
        )
        self.assertAlmostEqual(reconstructed, explanation.predicted_probability)
        self.assertEqual(int(explanation.class_scores["tree_votes"].sum()), 150)
        self.assertIn("highest mean leaf probability", explanation.text)
        self.assertIn("exactly reconstructs", explanation.text)

    def test_lime_targets_each_black_box_prediction(self) -> None:
        X, y, feature_types = generate_synthetic_dataset(
            SyntheticDatasetConfig(n_samples=160, random_state=11)
        )
        background = X.iloc[1:]
        query = X.iloc[[0]]
        for name in BLACK_BOXES:
            with self.subTest(black_box=name):
                model = build_black_box(name, random_state=11).fit(
                    background,
                    y.iloc[1:],
                )
                explanation = explain_with_lime(
                    model,
                    background,
                    query,
                    feature_types,
                    num_samples=100,
                    random_state=11,
                )
                self.assertEqual(
                    explanation.predicted_class,
                    model.predict(query)[0],
                )
                self.assertEqual(len(explanation.contributions), X.shape[1])

    def test_complete_local_gym_run_reports_text_and_diagnostics(self) -> None:
        result = run_gym_experiment(
            SyntheticDatasetConfig(
                n_samples=240,
                continuous_features=3,
                integer_features=1,
                binary_features=1,
                n_classes=2,
                random_state=42,
            ),
            GymExperimentConfig(
                sample_size_per_class=40,
                max_components=2,
                neighbors_per_class=10,
                random_state=42,
            ),
        )

        self.assertIsNotNone(result.local)
        self.assertIsNotNone(result.black_box_decision)
        self.assertIsNotNone(result.lime)
        self.assertIsNone(result.counterfactual)
        self.assertIsNone(result.contrastive)
        self.assertIn("plain-fact explanation", result.local_text or "")
        self.assertEqual(
            result.local.predicted_class,
            result.lime.predicted_class,
        )
        pd.testing.assert_series_equal(result.local.query, result.lime.query)
        self.assertEqual(
            len(result.lime.contributions),
            result.X_train.shape[1],
        )
        self.assertTrue(
            set(result.lime.contributions["effect"]).issubset({
                f"Supports {result.local.predicted_class}",
                f"Opposes {result.local.predicted_class}",
            }),
        )
        self.assertGreater(result.timings["lime_explanation_seconds"], 0.0)
        self.assertGreater(result.timings["black_box_explanation_seconds"], 0.0)
        self.assertEqual(set(result.domain_diagnostics["declared_type"]), {
            "continuous",
            "integer",
            "binary",
        })
        self.assertEqual(
            set(result.class_fidelity["source_gmm_class"]),
            set(result.explainer.classes_),
        )
        self.assertGreater(result.timings["total_experiment_seconds"], 0.0)

        feature_order = result.explainer._feature_order()
        binary_position = feature_order.index("binary_1")
        figures = [
            result.explainer.plot_global()[0],
            result.explainer.plot_local(result.local)[0],
        ]
        for figure in figures:
            for line in figure.axes[0].lines:
                x_values = np.asarray(line.get_xdata(), dtype=float)
                if len(x_values) != len(feature_order):
                    continue
                binary_value = x_values[binary_position]
                self.assertTrue(
                    np.isclose(binary_value, 0.0)
                    or np.isclose(binary_value, 1.0)
                )
            plt.close(figure)

    def test_counterfactual_gym_run_is_valid_and_domain_safe(self) -> None:
        result = run_gym_experiment(
            SyntheticDatasetConfig(
                n_samples=240,
                continuous_features=3,
                integer_features=1,
                binary_features=1,
                n_classes=2,
                random_state=42,
            ),
            GymExperimentConfig(
                explanation_type="Counterfactual",
                sample_size_per_class=80,
                max_components=2,
                random_state=42,
            ),
        )

        explanation = result.counterfactual
        self.assertIsNotNone(explanation)
        self.assertIsNone(result.local)
        self.assertIsNone(result.lime)
        self.assertIn("counterfactual", result.counterfactual_text or "")
        self.assertEqual(
            result.model.predict(explanation.counterfactual.to_frame().T)[0],
            explanation.target_class,
        )
        self.assertTrue(
            (explanation.counterfactual >= result.X_train.min()).all()
        )
        self.assertTrue(
            (explanation.counterfactual <= result.X_train.max()).all()
        )
        self.assertTrue(
            np.isclose(
                explanation.counterfactual["integer_1"],
                np.rint(explanation.counterfactual["integer_1"]),
            )
        )
        self.assertIn(explanation.counterfactual["binary_1"], {0.0, 1.0})
        self.assertGreater(result.timings["counterfactual_seconds"], 0.0)

    def test_contrastive_gym_run_has_fact_and_foil(self) -> None:
        result = run_gym_experiment(
            SyntheticDatasetConfig(
                n_samples=240,
                continuous_features=3,
                integer_features=1,
                binary_features=1,
                n_classes=3,
                random_state=19,
            ),
            GymExperimentConfig(
                explanation_type="Contrastive",
                sample_size_per_class=50,
                max_components=2,
                random_state=19,
            ),
        )

        explanation = result.contrastive
        self.assertIsNotNone(explanation)
        self.assertIsNone(result.local)
        self.assertIsNone(result.lime)
        self.assertNotEqual(explanation.fact_class, explanation.foil_class)
        self.assertIn("rather than", result.contrastive_text or "")
        self.assertEqual(
            len(explanation.differences),
            result.X_train.shape[1],
        )
        self.assertGreater(result.timings["contrastive_seconds"], 0.0)

    def test_complete_global_gym_run_omits_local_result(self) -> None:
        result = run_gym_experiment(
            SyntheticDatasetConfig(
                n_samples=160,
                continuous_features=3,
                integer_features=0,
                binary_features=0,
                random_state=5,
            ),
            GymExperimentConfig(
                explanation_type="Global plain-fact",
                sample_size_per_class=30,
                max_components=2,
                random_state=5,
            ),
        )

        self.assertIsNone(result.local)
        self.assertIsNone(result.local_text)
        self.assertIsNone(result.black_box_decision)
        self.assertIsNone(result.lime)
        self.assertIsNone(result.counterfactual)
        self.assertIsNone(result.contrastive)
        self.assertEqual(result.timings["lime_explanation_seconds"], 0.0)
        self.assertIn("Global plain-fact explanation", result.global_text)
        self.assertFalse(result.global_summary.empty)

        figure, axis = result.explainer.plot_global()
        self.assertNotIn("Query", [line.get_label() for line in axis.lines])
        plt.close(figure)

    def test_streamlit_global_explanation_renders_plot(self) -> None:
        try:
            from streamlit.testing.v1 import AppTest
        except ImportError:
            self.skipTest("Install the gym extra to test the Streamlit interface.")

        app_path = (
            Path(__file__).parents[1] / "src" / "gmm_xai" / "gym_app.py"
        )
        app = AppTest.from_file(str(app_path), default_timeout=20).run()
        app.selectbox[2].set_value("Global plain-fact")
        app.button[0].click().run(timeout=120)

        self.assertEqual(app.exception, [])
        self.assertIn(
            "Global plain-fact explanation",
            [subheader.value for subheader in app.subheader],
        )
        self.assertEqual(_streamlit_image_count(app), 1)

        app.selectbox[3].set_value("Layperson").run()
        app.button[0].click().run(timeout=120)
        self.assertEqual(app.exception, [])
        self.assertIn(
            "Overall patterns behind the model's results",
            [subheader.value for subheader in app.subheader],
        )
        self.assertIn(
            "Typical measurement ranges",
            [subheader.value for subheader in app.subheader],
        )

    def test_streamlit_counterfactual_and_contrastive_modes_render(self) -> None:
        try:
            from streamlit.testing.v1 import AppTest
        except ImportError:
            self.skipTest("Install the gym extra to test the Streamlit interface.")

        app_path = (
            Path(__file__).parents[1] / "src" / "gmm_xai" / "gym_app.py"
        )
        expectations = {
            "Counterfactual": (
                "Counterfactual feature changes",
                "Measurements changed",
            ),
            "Contrastive": (
                "Contrastive feature evidence",
                "Measurements favoring one result",
            ),
        }
        for mode, (technical_subheader, layperson_subheader) in expectations.items():
            with self.subTest(mode=mode):
                app = AppTest.from_file(
                    str(app_path), default_timeout=20
                ).run()
                app.selectbox[2].set_value(mode).run()
                app.button[0].click().run(timeout=120)
                self.assertEqual(app.exception, [])
                self.assertIn(
                    technical_subheader,
                    [subheader.value for subheader in app.subheader],
                )
                self.assertEqual(_streamlit_image_count(app), 1)

                app.selectbox[3].set_value("Layperson").run()
                app.button[0].click().run(timeout=120)
                self.assertEqual(app.exception, [])
                self.assertIn(
                    layperson_subheader,
                    [subheader.value for subheader in app.subheader],
                )
                self.assertEqual(_streamlit_image_count(app), 1)

    def test_streamlit_app_initial_screen_renders(self) -> None:
        try:
            from streamlit.testing.v1 import AppTest
        except ImportError:
            self.skipTest("Install the gym extra to test the Streamlit interface.")

        app_path = (
            Path(__file__).parents[1] / "src" / "gmm_xai" / "gym_app.py"
        )
        app = AppTest.from_file(str(app_path), default_timeout=20).run()
        self.assertEqual(app.exception, [])
        self.assertEqual(app.title[0].value, "🧪 GMM-XAI Research Gym")
        self.assertEqual(app.selectbox[0].label, "Source")
        self.assertEqual(app.button[0].label, "Run experiment")

        app.button[0].click().run(timeout=120)
        self.assertEqual(app.exception, [])
        self.assertEqual(
            [metric.label for metric in app.metric[:4]],
            ["Held-out accuracy", "Observations", "Features", "Total runtime"],
        )
        self.assertIn("LIME surrogate R²", [metric.label for metric in app.metric])
        self.assertTrue(
            any("plain-fact explanation" in block.value for block in app.markdown)
        )
        self.assertTrue(
            any("Algorithm animation" in block.value for block in app.markdown)
        )
        self.assertTrue(
            any(
                "How the black box reached this output" in block.value
                for block in app.markdown
            )
        )
        self.assertIn(
            "LIME feature contributions",
            [subheader.value for subheader in app.subheader],
        )
        self.assertNotIn(
            "Feature-level distance decomposition",
            [subheader.value for subheader in app.subheader],
        )
        self.assertEqual(_streamlit_image_count(app), 2)

    def test_streamlit_layperson_explanation_uses_plain_labels(self) -> None:
        try:
            from streamlit.testing.v1 import AppTest
        except ImportError:
            self.skipTest("Install the gym extra to test the Streamlit interface.")

        app_path = (
            Path(__file__).parents[1] / "src" / "gmm_xai" / "gym_app.py"
        )
        app = AppTest.from_file(str(app_path), default_timeout=20).run()
        self.assertEqual(app.selectbox[3].label, "Audience")
        app.selectbox[3].set_value("Layperson").run()
        app.button[0].click().run(timeout=120)

        self.assertEqual(app.exception, [])
        metric_labels = [metric.label for metric in app.metric]
        self.assertIn("Test accuracy", metric_labels)
        self.assertIn("Model support", metric_labels)
        self.assertIn("Approximation quality", metric_labels)
        markdown = [block.value for block in app.markdown]
        self.assertTrue(
            any("How the model reached this result" in value for value in markdown)
        )
        self.assertTrue(
            any("See how the model builds its result" in value for value in markdown)
        )
        self.assertFalse(
            any("Random-forest path contributions" in value for value in markdown)
        )
        self.assertIn(
            "LIME estimated measurement effects",
            [subheader.value for subheader in app.subheader],
        )

    def test_gym_launcher_defaults_to_localhost(self) -> None:
        try:
            from streamlit.web import cli as streamlit_cli
        except ImportError:
            self.skipTest("Install the gym extra to test the Streamlit launcher.")

        from gmm_xai import gym_app

        original_arguments = sys.argv
        try:
            sys.argv = ["gmm-xai-gym"]
            with patch.object(streamlit_cli, "main", return_value=0):
                self.assertEqual(gym_app.main(), 0)
            launched_arguments = list(sys.argv)
        finally:
            sys.argv = original_arguments

        self.assertIn("--server.address", launched_arguments)
        self.assertIn("127.0.0.1", launched_arguments)
        self.assertIn("--browser.gatherUsageStats", launched_arguments)


if __name__ == "__main__":
    unittest.main()
