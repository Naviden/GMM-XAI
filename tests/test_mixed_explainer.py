"""End-to-end tests for explanations over raw mixed-type pandas data."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal, assert_series_equal
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from gmm_xai.mixed_backend import MixedMixtureBackend
from gmm_xai.mixed_explainer import MixedGMMExplainer


def _mixed_data(seed: int = 18) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    observations = 180
    group = np.repeat([0, 1], observations // 2)
    frame = pd.DataFrame(
        {
            "amount": rng.normal(np.where(group == 0, -2.2, 2.2), 0.45),
            "visits": np.rint(
                rng.normal(np.where(group == 0, 3.0, 9.0), 1.0)
            ).astype(int),
            "colour": np.where(
                rng.random(observations) < 0.88,
                np.where(group == 0, "amber", "violet"),
                np.where(group == 0, "violet", "amber"),
            ),
        }
    )
    return frame, group


def _mixed_model(frame: pd.DataFrame, target: np.ndarray) -> Pipeline:
    preprocessing = ColumnTransformer(
        [
            ("numeric", StandardScaler(), ["amount", "visits"]),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                ["colour"],
            ),
        ]
    )
    return Pipeline(
        [
            ("preprocessing", preprocessing),
            ("classifier", LogisticRegression(max_iter=500, random_state=5)),
        ]
    ).fit(frame, target)


def _fitted_explainer(*, importance_mode: str = "behavioral") -> tuple[
    MixedGMMExplainer, pd.DataFrame
]:
    frame, target = _mixed_data()
    model = _mixed_model(frame, target)
    explainer = MixedGMMExplainer(
        model,
        feature_types={
            "amount": "continuous",
            "visits": "integer",
            "colour": "categorical",
        },
        backend=MixedMixtureBackend(n_init=2, max_iter=100),
        sample_size_per_class=160,
        fixed_components=1,
        random_state=27,
        importance_mode=importance_mode,
        importance_repeats=3,
    ).fit(frame)
    return explainer, frame


def test_raw_string_categories_and_original_feature_weights() -> None:
    explainer, frame = _fitted_explainer()

    assert frame["colour"].dtype == object
    assert list(explainer.importance_weights_.index) == [
        "amount",
        "visits",
        "colour",
    ]
    assert explainer.importance_weights_.sum() == pytest.approx(1.0)
    assert set(explainer.samples_["colour"]) <= {"amber", "violet"}
    assert explainer.timings_["total_fit_seconds"] > 0.0
    assert explainer.timings_["mixed_backend_seconds"] > 0.0


def test_global_categorical_probabilities_and_modes_are_exposed() -> None:
    explainer, _ = _fitted_explainer(importance_mode="uniform")
    global_explanation = explainer.explain_global()

    probabilities = global_explanation.categorical_summary
    grouped = probabilities.groupby(
        ["class_id", "feature"], observed=True
    )["probability"].sum()
    np.testing.assert_allclose(grouped.to_numpy(), 1.0, atol=1e-12)
    assert probabilities.groupby(["class_id", "feature"], observed=True)[
        "is_mode"
    ].sum().eq(1).all()
    assert set(probabilities["level"]) == {
        "amber",
        "violet",
        explainer.feature_space_.category_oov_levels_["colour"],
    }
    assert set(global_explanation.numeric_summary["feature"]) == {
        "amount",
        "visits",
    }
    assert global_explanation.elapsed_seconds >= 0.0


def test_local_contributions_sum_exactly_to_squared_distance_and_text_mentions_category() -> None:
    explainer, frame = _fitted_explainer(importance_mode="uniform")
    explanation = explainer.explain_local(frame.iloc[[14]])

    for row in explanation.distances.itertuples(index=False):
        contributions = explanation.contributions.loc[
            explanation.contributions["class_id"] == row.class_id,
            "weighted_squared_dissimilarity",
        ].sum()
        assert contributions == pytest.approx(row.squared_profile_distance, abs=1e-14)
        assert row.profile_distance**2 == pytest.approx(
            row.squared_profile_distance, abs=1e-14
        )

    categorical = explanation.contributions.loc[
        explanation.contributions["feature"] == "colour"
    ]
    expected = 1.0 - categorical["category_probability"].to_numpy(dtype=float)
    np.testing.assert_allclose(
        categorical["feature_dissimilarity"].to_numpy(dtype=float), expected
    )
    technical = explainer.explain_local_text(explanation, audience="Technical")
    layperson = explainer.explain_local_text(explanation, audience="Layperson")
    assert "Categorical evidence" in technical
    assert "colour" in layperson


def test_contrastive_feature_advantages_reconstruct_distance_difference() -> None:
    explainer, frame = _fitted_explainer(importance_mode="uniform")
    explanation = explainer.explain_contrastive(frame.iloc[[12]], foil_class=1)

    observed = explanation.differences["contrastive_advantage"].sum()
    expected = (
        (1.0 - explanation.foil_similarity_percent / 100.0) ** 2
        - (1.0 - explanation.fact_similarity_percent / 100.0) ** 2
    )
    assert observed == pytest.approx(expected, abs=1e-12)
    colour = explanation.differences.loc[
        explanation.differences["feature"] == "colour"
    ].iloc[0]
    assert 0.0 <= colour["fact_category_probability"] <= 1.0
    assert 0.0 <= colour["foil_category_probability"] <= 1.0


def test_counterfactual_has_valid_category_and_attains_target() -> None:
    explainer, frame = _fitted_explainer(importance_mode="uniform")
    query = frame.iloc[[8]]
    factual = int(explainer.model.predict(query)[0])
    target = 1 - factual
    explanation = explainer.explain_counterfactual(query, target_class=target)

    assert explanation.counterfactual["colour"] in {"amber", "violet"}
    candidate = explanation.counterfactual.to_frame().T
    # Restore the original numeric dtypes before giving the row to the pipeline.
    candidate = explainer.feature_space_.repair_samples(candidate)
    assert int(explainer.model.predict(candidate)[0]) == target
    assert explanation.target_class == target
    assert explanation.valid_candidate_count > 0
    assert explanation.weighted_distance == pytest.approx(
        np.sqrt(explanation.changes["weighted_squared_change"].sum())
    )
    categorical_change = explanation.changes.loc[
        explanation.changes["feature"] == "colour"
    ].iloc[0]
    assert categorical_change["feature_dissimilarity"] in {0.0, 1.0}


def test_user_facing_text_formats_numpy_scalars_without_repr_or_exponents() -> None:
    explainer, frame = _fitted_explainer(importance_mode="uniform")

    assert explainer._format_value(np.float64(-984.0)) == "-984"
    assert explainer._format_value(np.float64(1060.0)) == "1060"
    assert explainer._format_value(np.float64(1.0)) == "1"

    explainer.numeric_summary_.loc[
        :, ["median", "lower", "upper"]
    ] = np.float64(1060.0)
    global_text = explainer.explain_global_text(top_features=3, audience="Layperson")
    assert "1060" in global_text
    assert "e+" not in global_text.lower()

    local = explainer.explain_local(frame.iloc[[14]])
    floating_label = np.float64(float(local.predicted_class))
    local_text = explainer.explain_local_text(
        replace(local, predicted_class=floating_label), audience="Layperson"
    )
    assert f"model result {int(floating_label)}." in local_text
    assert f"model result {floating_label}." not in local_text

    factual = int(explainer.model.predict(frame.iloc[[8]])[0])
    counterfactual = explainer.explain_counterfactual(
        frame.iloc[[8]], target_class=1 - factual
    )
    changes = counterfactual.changes.copy()
    changed_index = changes.index[changes["changed"]][0]
    changes.loc[changed_index, "factual_value"] = np.float64(0.0)
    changes.loc[changed_index, "counterfactual_value"] = np.float64(-984.0)
    counterfactual_text = explainer.explain_counterfactual_text(
        replace(counterfactual, changes=changes), audience="Layperson"
    )
    assert "np.float64" not in counterfactual_text
    assert "to -984" in counterfactual_text


def test_pure_categorical_fit_and_deterministic_outputs() -> None:
    rng = np.random.default_rng(99)
    observations = 160
    target = np.repeat(["left", "right"], observations // 2)
    frame = pd.DataFrame(
        {
            "shape": np.where(
                rng.random(observations) < 0.9,
                np.where(target == "left", "round", "square"),
                np.where(target == "left", "square", "round"),
            ),
            "region": np.where(
                rng.random(observations) < 0.85,
                np.where(target == "left", "north", "south"),
                "central",
            ),
        }
    )
    model = Pipeline(
        [
            ("encode", OneHotEncoder(handle_unknown="ignore")),
            ("classifier", LogisticRegression(max_iter=500, random_state=4)),
        ]
    ).fit(frame, target)
    arguments = dict(
        feature_types={"shape": "categorical", "region": "categorical"},
        backend=MixedMixtureBackend(n_init=2, max_iter=100),
        sample_size_per_class=120,
        fixed_components=1,
        random_state=45,
        importance_mode="uniform",
    )
    first = MixedGMMExplainer(model, **arguments).fit(frame)
    second = MixedGMMExplainer(model, **arguments).fit(frame)

    assert first.explain_global().numeric_summary.empty
    assert set(first.samples_["shape"]) <= {"round", "square"}
    assert set(first.samples_["region"]) <= {"north", "south", "central"}
    assert_frame_equal(first.samples_, second.samples_)
    assert_frame_equal(first.numeric_summary_, second.numeric_summary_)
    assert_frame_equal(first.categorical_summary_, second.categorical_summary_)
    first_local = first.explain_local(frame.iloc[[0]])
    second_local = second.explain_local(frame.iloc[[0]])
    assert_frame_equal(first_local.distances, second_local.distances)
    assert_frame_equal(first_local.contributions, second_local.contributions)
    assert_series_equal(first_local.query, second_local.query)


def test_unseen_acs_category_uses_smoothed_oov_without_test_leakage() -> None:
    """Regression for ACS POBP=463 appearing only outside the background."""

    rows = 100
    signal = np.linspace(-2.0, 2.0, rows)
    background = pd.DataFrame(
        {
            "signal": signal,
            "place_of_birth": np.where(
                np.arange(rows) % 2 == 0, "pobp_001", "pobp_002"
            ),
        }
    )
    target = (signal >= 0.0).astype(int)
    model = Pipeline(
        [
            (
                "preprocessing",
                ColumnTransformer(
                    [
                        ("numeric", StandardScaler(), ["signal"]),
                        (
                            "categorical",
                            OneHotEncoder(handle_unknown="ignore"),
                            ["place_of_birth"],
                        ),
                    ]
                ),
            ),
            (
                "classifier",
                LogisticRegression(max_iter=500, random_state=9),
            ),
        ]
    ).fit(background, target)
    held_out = pd.DataFrame(
        {"signal": [0.25, -0.25], "place_of_birth": ["pobp_463", "pobp_001"]}
    )
    explainer = MixedGMMExplainer(
        model,
        feature_types={"signal": "continuous", "place_of_birth": "categorical"},
        backend=MixedMixtureBackend(n_init=1, max_iter=60, dirichlet_alpha=1.0),
        sample_size_per_class=40,
        fixed_components=1,
        random_state=31,
        importance_mode="behavioral",
        importance_repeats=1,
    ).fit(background, X_evaluation=held_out)

    space = explainer.feature_space_
    oov = space.category_oov_levels_["place_of_birth"]
    assert space.category_levels_["place_of_birth"] == ("pobp_001", "pobp_002")
    assert "pobp_463" not in space.category_model_levels_["place_of_birth"]
    assert oov in space.category_model_levels_["place_of_birth"]
    # The fitted likelihood/BIC schema remains observed-only.
    assert explainer.backend_result_.schema.category_levels["place_of_birth"] == (
        "pobp_001",
        "pobp_002",
    )

    component_probabilities = explainer.backend_result_.categorical_probabilities
    assert oov in set(component_probabilities["level"])
    grouped = component_probabilities.groupby(
        ["class_id", "component", "feature"], observed=True
    )["probability"].sum()
    np.testing.assert_allclose(grouped.to_numpy(dtype=float), 1.0, atol=1e-12)
    oov_rows = component_probabilities.loc[
        component_probabilities["level"] == oov
    ]
    memberships = explainer.backend_result_.components.set_index(
        ["class_id", "component"]
    )["effective_membership"]
    for row in oov_rows.itertuples(index=False):
        expected = 1.0 / (float(memberships.loc[(row.class_id, row.component)]) + 3.0)
        assert row.probability == pytest.approx(expected)

    query = held_out.iloc[[0]]
    explanation = explainer.explain_local(query)
    assert explanation.query["place_of_birth"] == "pobp_463"
    categorical = explanation.contributions.loc[
        explanation.contributions["feature"] == "place_of_birth"
    ]
    assert categorical["query_value"].eq("pobp_463").all()
    assert categorical["category_probability"].between(0.0, 1.0, inclusive="neither").all()
    assert (
        space.transform(query).categorical.iloc[0]["place_of_birth"] == oov
    )

    # Transforming any later test-only code must neither learn that code nor
    # replace the reserved token with a test-dependent value.
    before = space.category_model_levels_["place_of_birth"]
    another = query.copy()
    another.loc[another.index[0], "place_of_birth"] = "pobp_999"
    assert space.transform(another).categorical.iloc[0]["place_of_birth"] == oov
    assert space.category_model_levels_["place_of_birth"] == before
