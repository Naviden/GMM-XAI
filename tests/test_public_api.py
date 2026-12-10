"""Tests for the concise package-level GMM-XAI interface."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from gmm_xai import GMMXAI, Explanation, infer_feature_types


def _example() -> tuple[pd.DataFrame, np.ndarray, Pipeline]:
    rng = np.random.default_rng(2026)
    target = np.repeat([0, 1], 70)
    frame = pd.DataFrame(
        {
            "income": rng.normal(np.where(target == 0, 25.0, 75.0), 5.0),
            "visits": np.rint(rng.normal(np.where(target == 0, 2.0, 8.0), 0.6)).astype(
                int
            ),
            "member": target.astype(bool),
            "region": np.where(target == 0, "south", "north"),
        }
    )
    preprocessing = ColumnTransformer(
        [
            ("numeric", StandardScaler(), ["income", "visits"]),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                ["member", "region"],
            ),
        ]
    )
    model = Pipeline(
        [
            ("preprocessing", preprocessing),
            ("classifier", LogisticRegression(max_iter=500, random_state=8)),
        ]
    ).fit(frame, target)
    return frame, target, model


def test_feature_type_inference_is_sensible_and_overridable() -> None:
    frame, _, _ = _example()
    assert infer_feature_types(frame) == {
        "income": "continuous",
        "visits": "integer",
        "member": "binary",
        "region": "categorical",
    }


def test_two_line_workflow_returns_text_and_structured_data() -> None:
    frame, _, model = _example()
    explainer = GMMXAI(
        model,
        sample_size=100,
        n_components=1,
        importance="uniform",
        random_state=17,
        n_init=1,
    ).fit(frame)

    result = explainer.explain(frame.iloc[0])
    assert isinstance(result, Explanation)
    assert result.mode == "local"
    assert result.text == str(result)
    assert result.data.predicted_class == model.predict(frame.iloc[[0]])[0]
    assert explainer.feature_types_["region"] == "categorical"
    assert set(explainer.classes_) == {0, 1}


def test_all_modes_share_one_simple_entry_point() -> None:
    frame, _, model = _example()
    explainer = GMMXAI(
        model,
        sample_size=120,
        n_components=1,
        importance="uniform",
        audience="Layperson",
        random_state=31,
        n_init=1,
    ).fit(frame)
    query = frame.iloc[0]

    global_result = explainer.explain(mode="global")
    contrastive = explainer.explain(query, mode="contrastive")
    counterfactual = explainer.explain(query, mode="counterfactual")

    assert global_result.mode == "global"
    assert len(global_result.data.profiles) == 2
    assert contrastive.data.fact_class != contrastive.data.foil_class
    assert counterfactual.data.factual_class != counterfactual.data.target_class
    assert counterfactual.data.valid_candidate_count > 0
    assert "not advice" in counterfactual.text


def test_invalid_mode_has_a_short_actionable_error() -> None:
    frame, _, model = _example()
    explainer = GMMXAI(
        model,
        sample_size=80,
        n_components=1,
        importance="uniform",
        n_init=1,
    ).fit(frame)
    with pytest.raises(ValueError, match="mode must be one of"):
        explainer.explain(frame.iloc[0], mode="shap")
