"""Tests for the mixed tabular feature-space abstraction."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from gmm_xai.feature_space import MixedFeatureSpace, MixedRepresentation


def _training_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "continuous": pd.Series([10.0, 20.0, 30.0], dtype="float32"),
            "integer": pd.Series([1, 3, 5], dtype="int64"),
            "binary": pd.Series(["no", "yes", "no"], dtype="string"),
            "colour": pd.Series(
                pd.Categorical(
                    ["red", "blue", "red"],
                    categories=["blue", "green", "red"],
                    ordered=True,
                )
            ),
        }
    )


def _feature_types() -> dict[str, str]:
    return {
        "continuous": "continuous",
        "integer": "integer",
        "binary": "binary",
        "colour": "categorical",
    }


def test_fit_transform_splits_numeric_and_categorical_blocks() -> None:
    frame = _training_frame()
    space = MixedFeatureSpace(_feature_types())

    representation = space.fit_transform(frame)

    assert isinstance(representation, MixedRepresentation)
    assert list(representation.numeric.columns) == ["continuous", "integer"]
    assert list(representation.categorical.columns) == ["binary", "colour"]
    np.testing.assert_allclose(
        representation.numeric.to_numpy(),
        [[0.0, 0.0], [0.5, 0.5], [1.0, 1.0]],
    )
    assert representation.categorical["binary"].tolist() == ["no", "yes", "no"]
    assert list(space.category_levels_["binary"]) == ["no", "yes"]
    # "green" is a declared pandas category, but was not observed in training.
    assert list(space.category_levels_["colour"]) == ["blue", "red"]
    assert list(representation.categorical["colour"].cat.categories) == [
        "blue",
        "red",
    ]


def test_unknown_categories_are_strict_by_default_and_train_only() -> None:
    space = MixedFeatureSpace(_feature_types()).fit(_training_frame())
    query = _training_frame().iloc[[0]].copy()
    query["colour"] = query["colour"].astype(object)
    query.loc[query.index[0], "colour"] = "green"

    with pytest.raises(ValueError, match="not seen during fitting"):
        space.transform(query)

    permissive = space.transform(query, strict=False)
    oov = space.category_oov_levels_["colour"]
    assert permissive.categorical.iloc[0]["colour"] == oov
    assert "green" not in space.category_levels_["colour"]
    assert space.category_model_levels_["colour"] == ("blue", "red", oov)

    # A different held-out label maps to exactly the same training-derived
    # token and cannot expand the fitted vocabulary.
    second = query.copy()
    second.loc[second.index[0], "colour"] = "ultraviolet"
    second_representation = space.transform(second, strict=False)
    assert second_representation.categorical.iloc[0]["colour"] == oov
    assert "ultraviolet" not in space.category_model_levels_["colour"]


def test_transform_reorders_columns_and_inverse_projects_numeric_values() -> None:
    space = MixedFeatureSpace(_feature_types()).fit(_training_frame())
    reordered = _training_frame().loc[
        :, ["colour", "binary", "integer", "continuous"]
    ]

    representation = space.transform(reordered)
    assert list(representation.numeric.columns) == ["continuous", "integer"]
    assert list(representation.categorical.columns) == ["binary", "colour"]

    normalized = pd.DataFrame(
        {"continuous": [-0.5, 1.5], "integer": [0.4, 0.9]},
        index=["low", "high"],
    )
    projected = space.inverse_numeric(normalized, project=True)
    assert projected["continuous"].tolist() == [10.0, 30.0]
    assert projected["integer"].tolist() == [3, 5]
    assert is_integer_series(projected["integer"])


def test_repair_samples_projects_numeric_and_categorical_domains() -> None:
    space = MixedFeatureSpace(_feature_types()).fit(_training_frame())
    samples = pd.DataFrame(
        {
            "continuous": [-100.0, np.inf, 100.0],
            "integer": [1.6, np.nan, 9.2],
            "binary": ["unknown", None, "yes"],
            "colour": ["green", "blue", None],
        }
    )

    repaired = space.repair_samples(samples)

    assert repaired["continuous"].tolist() == [10.0, 20.0, 30.0]
    assert repaired["integer"].tolist() == [2, 3, 5]
    assert repaired["binary"].tolist() == ["no", "no", "yes"]
    assert repaired["colour"].astype(str).tolist() == ["red", "blue", "red"]
    assert str(repaired["binary"].dtype).startswith("string")
    assert isinstance(repaired["colour"].dtype, pd.CategoricalDtype)
    assert repaired["colour"].cat.ordered is True
    space.validate_samples(repaired)


def test_per_feature_dissimilarity_uses_numeric_delta_and_category_mismatch() -> None:
    training = pd.DataFrame(
        {
            "continuous": [0.0, 10.0, 5.0],
            "integer": [0, 10, 4],
            "binary": ["no", "yes", "no"],
            "colour": ["red", "blue", "red"],
        }
    )
    space = MixedFeatureSpace(_feature_types()).fit(training)
    left = pd.Series(
        {"continuous": 0.0, "integer": 2, "binary": "no", "colour": "red"}
    )
    right = pd.DataFrame(
        [
            {"continuous": 5.0, "integer": 7, "binary": "yes", "colour": "red"},
            {"continuous": 10.0, "integer": 2, "binary": "no", "colour": "blue"},
        ],
        index=["a", "b"],
    )

    distances = space.per_feature_dissimilarity(left, right)

    assert list(distances.index) == ["a", "b"]
    np.testing.assert_allclose(
        distances.to_numpy(),
        [[0.5, 0.5, 1.0, 0.0], [1.0, 0.0, 0.0, 1.0]],
    )


def test_profile_uses_deterministic_numeric_medians_and_categorical_modes() -> None:
    space = MixedFeatureSpace(_feature_types()).fit(_training_frame())
    profile = space.profile(_training_frame())

    assert profile["continuous"] == 20.0
    assert profile["integer"] == 3
    assert profile["binary"] == "no"
    assert profile["colour"] == "red"


def test_fitted_state_round_trips_through_json() -> None:
    frame = _training_frame()
    space = MixedFeatureSpace(_feature_types()).fit(frame)

    encoded = json.dumps(space.to_dict())
    restored = MixedFeatureSpace.from_dict(json.loads(encoded))

    original = space.transform(frame)
    round_tripped = restored.transform(frame)
    pd.testing.assert_frame_equal(original.numeric, round_tripped.numeric)
    assert round_tripped.categorical.astype(str).equals(
        original.categorical.astype(str)
    )
    assert restored.category_levels_ == space.category_levels_
    assert restored.category_oov_levels_ == space.category_oov_levels_
    assert restored.category_model_levels_ == space.category_model_levels_
    assert restored.feature_dtypes_["colour"].ordered is True


def test_reserved_oov_token_is_collision_free() -> None:
    frame = pd.DataFrame(
        {"group": ["__GMM_XAI_OOV__", "ordinary", "ordinary"]}
    )
    space = MixedFeatureSpace(
        {"group": "categorical"}, strict_unknown=False
    ).fit(frame)

    assert space.category_oov_levels_["group"] == "__GMM_XAI_OOV___1"
    transformed = space.transform(pd.DataFrame({"group": ["held_out"]}))
    assert transformed.categorical.iloc[0, 0] == "__GMM_XAI_OOV___1"


def test_categorical_only_feature_space_and_binary_label_validation() -> None:
    frame = pd.DataFrame({"flag": [False, True, False], "group": ["b", "a", "b"]})
    space = MixedFeatureSpace(
        {"flag": "binary", "group": "categorical"}
    ).fit(frame)

    representation = space.transform(frame)
    assert representation.numeric.shape == (3, 0)
    assert representation.categorical.equals(frame)

    invalid = pd.DataFrame({"flag": ["a", "b", "c"], "group": [1, 1, 2]})
    with pytest.raises(ValueError, match="declared binary"):
        MixedFeatureSpace(
            {"flag": "binary", "group": "categorical"}
        ).fit(invalid)


def test_integer_declaration_rejects_fractional_values() -> None:
    frame = _training_frame()
    frame["integer"] = [1.0, 2.5, 3.0]

    with pytest.raises(ValueError, match="declared integer"):
        MixedFeatureSpace(_feature_types()).fit(frame)


def is_integer_series(series: pd.Series) -> bool:
    return bool(np.issubdtype(series.dtype, np.integer))
