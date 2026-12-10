"""Typed feature-space utilities for mixed tabular explanations.

The original GMM-XAI implementation represents every feature as a numeric
coordinate.  This module provides the small, model-independent abstraction
needed by a mixed Gaussian--categorical backend: continuous and integer
features are min--max normalized, while binary and categorical features keep
their original labels.

Category vocabularies are learned exclusively from the frame passed to
``fit``.  Each categorical feature also receives a deterministic reserved
out-of-vocabulary (OOV) token.  A non-strict transformation maps every unseen
level to that token without adding the evaluation value to the fitted support;
strict transformations retain the useful schema-checking behaviour.
``repair_samples`` is the explicit opt-in operation for projecting generated
rows back onto the fitted numeric domains and observed categorical supports.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from typing import Any, Mapping

import numpy as np
import pandas as pd
from pandas.api.types import (
    CategoricalDtype,
    is_bool_dtype,
    is_float_dtype,
    is_integer_dtype,
    pandas_dtype,
)
from sklearn.preprocessing import MinMaxScaler


SUPPORTED_FEATURE_TYPES = frozenset(
    {"continuous", "integer", "binary", "categorical"}
)
NUMERIC_FEATURE_TYPES = frozenset({"continuous", "integer"})
CATEGORICAL_FEATURE_TYPES = frozenset({"binary", "categorical"})
OOV_CATEGORY_PREFIX = "__GMM_XAI_OOV__"


@dataclass(frozen=True)
class MixedRepresentation:
    """A frame split into normalized numeric and raw categorical blocks.

    Both blocks retain the source row index.  Either block may have zero
    columns, which makes the representation suitable for numeric-only and
    categorical-only datasets as well as genuinely mixed data.
    """

    numeric: pd.DataFrame
    categorical: pd.DataFrame

    def __post_init__(self) -> None:
        if not self.numeric.index.equals(self.categorical.index):
            raise ValueError("numeric and categorical blocks must share an index.")

    @property
    def n_rows(self) -> int:
        """Number of represented observations."""

        return len(self.numeric.index)


class MixedFeatureSpace:
    """Fit and apply a deterministic mixed-data representation.

    Parameters
    ----------
    feature_types:
        Mapping from every input column to one of ``continuous``, ``integer``,
        ``binary``, or ``categorical``.  Binary variables use the categorical
        block and may retain labels such as ``"yes"``/``"no"``.
    strict_unknown:
        Whether :meth:`transform` rejects categorical levels absent from the
        training frame.  The default is deliberately strict.  Passing
        ``strict=False`` maps them to a reserved training-derived OOV token;
        generated data should normally use :meth:`repair_samples` instead.

    Notes
    -----
    The fitted object can be pickled directly.  :meth:`to_dict` and
    :meth:`from_dict` additionally provide a JSON-compatible state for the
    scalar category labels normally used in tabular datasets.
    """

    STATE_VERSION = 2

    def __init__(
        self,
        feature_types: Mapping[str, str],
        *,
        strict_unknown: bool = True,
    ) -> None:
        if not isinstance(feature_types, Mapping) or not feature_types:
            raise ValueError("feature_types must be a non-empty mapping.")
        if not all(isinstance(feature, str) for feature in feature_types):
            raise TypeError("All feature names must be strings.")

        resolved = dict(feature_types)
        unsupported = {
            feature: kind
            for feature, kind in resolved.items()
            if kind not in SUPPORTED_FEATURE_TYPES
        }
        if unsupported:
            raise ValueError(f"Unsupported feature types: {unsupported}.")

        self.feature_types = resolved
        self.strict_unknown = bool(strict_unknown)

    def fit(self, frame: pd.DataFrame) -> "MixedFeatureSpace":
        """Learn numeric bounds and categorical supports from training data."""

        ordered = self._prepare_frame(frame, name="frame", fitted=False)
        feature_names = tuple(ordered.columns)
        numeric_features = tuple(
            feature
            for feature in feature_names
            if self.feature_types[feature] in NUMERIC_FEATURE_TYPES
        )
        categorical_features = tuple(
            feature
            for feature in feature_names
            if self.feature_types[feature] in CATEGORICAL_FEATURE_TYPES
        )

        feature_dtypes: dict[str, Any] = {
            feature: ordered[feature].dtype for feature in feature_names
        }

        numeric_min: dict[str, float] = {}
        numeric_max: dict[str, float] = {}
        numeric_median: dict[str, float] = {}
        if numeric_features:
            numeric = self._numeric_block(
                ordered,
                numeric_features,
                check_integer=True,
                allow_nonfinite=False,
            )
            scaler: MinMaxScaler | None = MinMaxScaler()
            scaler.fit(numeric)
            for feature in numeric_features:
                values = numeric[feature].to_numpy(dtype=float)
                numeric_min[feature] = float(np.min(values))
                numeric_max[feature] = float(np.max(values))
                numeric_median[feature] = float(np.median(values))
        else:
            scaler = None

        category_levels: dict[str, tuple[Any, ...]] = {}
        category_modes: dict[str, Any] = {}
        category_oov_levels: dict[str, str] = {}
        for feature in categorical_features:
            series = ordered[feature]
            if series.isna().any():
                raise ValueError(
                    f"Training categorical feature {feature!r} contains missing "
                    "values; impute it before fitting the feature space."
                )
            levels = self._deterministic_levels(series)
            if not levels:
                raise ValueError(
                    f"Training categorical feature {feature!r} has no levels."
                )
            if self.feature_types[feature] == "binary" and len(levels) > 2:
                raise ValueError(
                    f"Feature {feature!r} is declared binary but has "
                    f"{len(levels)} observed levels."
                )
            category_levels[feature] = levels
            category_modes[feature] = self._deterministic_mode(series, levels)
            category_oov_levels[feature] = self._reserved_oov_level(levels)

        self.feature_names_ = feature_names
        self.numeric_features_ = numeric_features
        self.categorical_features_ = categorical_features
        self.feature_dtypes_ = feature_dtypes
        self.numeric_min_ = numeric_min
        self.numeric_max_ = numeric_max
        self.numeric_median_ = numeric_median
        self.category_levels_ = category_levels
        self.category_modes_ = category_modes
        self.category_oov_levels_ = category_oov_levels
        self.category_model_levels_ = {
            feature: (*category_levels[feature], category_oov_levels[feature])
            for feature in categorical_features
        }
        self.scaler_ = scaler
        self.n_features_in_ = len(feature_names)
        return self

    def fit_transform(self, frame: pd.DataFrame) -> MixedRepresentation:
        """Fit on ``frame`` and return its mixed representation."""

        return self.fit(frame).transform(frame)

    def transform(
        self,
        frame: pd.DataFrame,
        *,
        strict: bool | None = None,
    ) -> MixedRepresentation:
        """Return normalized numeric and raw categorical blocks.

        Numeric values outside the training range are allowed here and can
        consequently map below zero or above one.  Use :meth:`repair_samples`
        when generated values must be clipped to the fitted domain.
        """

        self._check_is_fitted()
        ordered = self._prepare_frame(frame, name="frame", fitted=True)
        self.validate(
            ordered,
            strict_unknown=self.strict_unknown if strict is None else bool(strict),
            check_numeric_domain=False,
        )

        if self.numeric_features_:
            numeric_raw = self._numeric_block(
                ordered,
                self.numeric_features_,
                check_integer=True,
                allow_nonfinite=False,
            )
            numeric = pd.DataFrame(
                self.scaler_.transform(numeric_raw),
                index=ordered.index,
                columns=self.numeric_features_,
                dtype=float,
            )
        else:
            numeric = pd.DataFrame(index=ordered.index)

        categorical = pd.DataFrame(index=ordered.index)
        reject_unknown = self.strict_unknown if strict is None else bool(strict)
        for feature in self.categorical_features_:
            series = ordered[feature]
            known = series.isin(self.category_levels_[feature])
            if not bool(known.all()):
                # Work in object space because an unseen value cannot be
                # assigned to a pandas Categorical with a training-only
                # vocabulary.  Crucially, all unseen values collapse to the
                # same pre-reserved token; their identities never enter the
                # fitted support.
                series = series.astype(object).copy()
                if not reject_unknown:
                    series.loc[~known] = self.category_oov_levels_[feature]
            elif isinstance(series.dtype, CategoricalDtype):
                # Remove declared-but-unobserved pandas categories before the
                # backend sees this block.  Otherwise metadata from the input
                # dtype would silently enlarge the fitted categorical model.
                series = series.cat.remove_unused_categories()
            categorical[feature] = series
        return MixedRepresentation(numeric=numeric, categorical=categorical)

    def validate(
        self,
        frame: pd.DataFrame,
        *,
        strict_unknown: bool | None = None,
        check_numeric_domain: bool = False,
    ) -> None:
        """Validate a raw frame against the fitted schema.

        Unknown category levels are rejected by default.  Set
        ``check_numeric_domain=True`` to additionally require numeric values
        to lie inside the training minima and maxima; this is useful for
        validating generated samples after projection.
        """

        self._check_is_fitted()
        ordered = self._prepare_frame(frame, name="frame", fitted=True)
        numeric = self._numeric_block(
            ordered,
            self.numeric_features_,
            check_integer=True,
            allow_nonfinite=False,
        )
        if check_numeric_domain:
            for feature in self.numeric_features_:
                values = numeric[feature].to_numpy(dtype=float)
                lower = self.numeric_min_[feature]
                upper = self.numeric_max_[feature]
                if np.any(values < lower) or np.any(values > upper):
                    raise ValueError(
                        f"Numeric feature {feature!r} contains values outside "
                        f"the fitted domain [{lower}, {upper}]."
                    )

        reject_unknown = (
            self.strict_unknown
            if strict_unknown is None
            else bool(strict_unknown)
        )
        for feature in self.categorical_features_:
            series = ordered[feature]
            if series.isna().any():
                raise ValueError(
                    f"Categorical feature {feature!r} contains missing values."
                )
            if reject_unknown:
                known = series.isin(self.category_levels_[feature])
                if not bool(known.all()):
                    unknown = self._deterministic_levels(series.loc[~known])
                    raise ValueError(
                        f"Categorical feature {feature!r} contains levels not "
                        f"seen during fitting: {list(unknown)!r}."
                    )

    def inverse_numeric(
        self,
        normalized: pd.DataFrame,
        *,
        project: bool = False,
    ) -> pd.DataFrame:
        """Invert a normalized numeric block.

        If ``project`` is true, values are clipped to their fitted domains and
        declared integer variables are rounded to the nearest integer.
        """

        self._check_is_fitted()
        block = self._prepare_numeric_input(normalized, name="normalized")
        if not self.numeric_features_:
            return pd.DataFrame(index=block.index)
        result = pd.DataFrame(
            self.scaler_.inverse_transform(block),
            index=block.index,
            columns=self.numeric_features_,
            dtype=float,
        )
        if project:
            result = self.project_numeric(result)
        return result

    def project_numeric(self, numeric: pd.DataFrame) -> pd.DataFrame:
        """Clip raw numeric values and round declared integer variables."""

        self._check_is_fitted()
        block = self._prepare_numeric_input(numeric, name="numeric")
        result = block.astype(float).copy()
        for feature in self.numeric_features_:
            values = result[feature].to_numpy(dtype=float)
            values = np.where(
                np.isfinite(values),
                values,
                self.numeric_median_[feature],
            )
            values = np.clip(
                values,
                self.numeric_min_[feature],
                self.numeric_max_[feature],
            )
            if self.feature_types[feature] == "integer":
                values = np.rint(values)
            result[feature] = values
            result[feature] = self._restore_numeric_dtype(result[feature], feature)
        return result

    def repair_samples(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Project generated rows onto the fitted mixed-data domain.

        Non-finite numeric values are replaced by the training median before
        clipping.  Unknown or missing categorical values are replaced by the
        deterministic training mode.  This operation is intentionally
        explicit: ordinary :meth:`transform` calls remain strict by default.
        """

        self._check_is_fitted()
        ordered = self._prepare_frame(frame, name="frame", fitted=True)
        repaired = ordered.copy()
        if self.numeric_features_:
            numeric = ordered.loc[:, self.numeric_features_].apply(
                pd.to_numeric,
                errors="coerce",
            )
            repaired.loc[:, self.numeric_features_] = self.project_numeric(numeric)

        for feature in self.categorical_features_:
            # Work in object space so that a generated categorical Series with
            # a restricted pandas category vocabulary can still receive the
            # fitted training mode during repair.
            repaired[feature] = repaired[feature].astype(object)
            known = repaired[feature].isin(self.category_levels_[feature])
            repaired.loc[~known, feature] = self.category_modes_[feature]
            repaired[feature] = self._restore_categorical_dtype(
                repaired[feature],
                feature,
            )

        # Assigning projected integer columns into a mixed frame can coerce
        # their dtype, so restore those columns once more after assignment.
        for feature in self.numeric_features_:
            repaired[feature] = self._restore_numeric_dtype(
                repaired[feature],
                feature,
            )
        return repaired.loc[:, self.feature_names_]

    def validate_samples(self, frame: pd.DataFrame) -> None:
        """Require generated rows to satisfy all fitted domain constraints."""

        self.validate(frame, strict_unknown=True, check_numeric_domain=True)

    def per_feature_dissimilarity(
        self,
        left: pd.DataFrame | pd.Series,
        right: pd.DataFrame | pd.Series,
    ) -> pd.DataFrame:
        """Compute mixed row-to-row dissimilarities for every feature.

        Numeric entries are absolute differences after training-derived
        min--max normalization.  Binary and categorical entries are zero for
        a match and one for a mismatch.  A one-row operand is broadcast over
        the other operand; otherwise both operands must have equal length.
        """

        left_frame = self._as_frame(left, name="left")
        right_frame = self._as_frame(right, name="right")
        left_representation = self.transform(left_frame)
        right_representation = self.transform(right_frame)

        left_length = left_representation.n_rows
        right_length = right_representation.n_rows
        if left_length != right_length and left_length != 1 and right_length != 1:
            raise ValueError(
                "left and right must have equal lengths, or one operand must "
                "contain exactly one row."
            )
        output_length = max(left_length, right_length)
        if left_length == 1 and output_length > 1:
            output_index = right_frame.index
        else:
            output_index = left_frame.index

        result = pd.DataFrame(
            index=output_index,
            columns=self.feature_names_,
            dtype=float,
        )
        for feature in self.numeric_features_:
            left_values = left_representation.numeric[feature].to_numpy(dtype=float)
            right_values = right_representation.numeric[feature].to_numpy(dtype=float)
            result[feature] = np.abs(
                self._broadcast(left_values, output_length)
                - self._broadcast(right_values, output_length)
            )
        for feature in self.categorical_features_:
            left_values = left_representation.categorical[feature].to_numpy()
            right_values = right_representation.categorical[feature].to_numpy()
            result[feature] = (
                self._broadcast(left_values, output_length)
                != self._broadcast(right_values, output_length)
            ).astype(float)
        return result.loc[:, self.feature_names_]

    def profile(self, frame: pd.DataFrame) -> pd.Series:
        """Return a deterministic median/mode profile in the raw feature space."""

        self._check_is_fitted()
        ordered = self._prepare_frame(frame, name="frame", fitted=True)
        self.validate(ordered)
        values: dict[str, Any] = {}
        for feature in self.numeric_features_:
            median = float(pd.to_numeric(ordered[feature]).median())
            if self.feature_types[feature] == "integer":
                median = int(np.rint(median))
            values[feature] = median
        for feature in self.categorical_features_:
            values[feature] = self._deterministic_mode(
                ordered[feature],
                self.category_levels_[feature],
            )
        return pd.Series(values, index=self.feature_names_, name="profile")

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible representation of the fitted state."""

        self._check_is_fitted()
        state = {
            "version": self.STATE_VERSION,
            "feature_names": list(self.feature_names_),
            "feature_types": dict(self.feature_types),
            "strict_unknown": self.strict_unknown,
            "feature_dtypes": {
                feature: str(dtype)
                for feature, dtype in self.feature_dtypes_.items()
            },
            "categorical_ordered": {
                feature: bool(dtype.ordered)
                for feature, dtype in self.feature_dtypes_.items()
                if isinstance(dtype, CategoricalDtype)
            },
            "numeric_min": dict(self.numeric_min_),
            "numeric_max": dict(self.numeric_max_),
            "numeric_median": dict(self.numeric_median_),
            "category_levels": {
                feature: [self._json_scalar(value) for value in levels]
                for feature, levels in self.category_levels_.items()
            },
            "category_modes": {
                feature: self._json_scalar(value)
                for feature, value in self.category_modes_.items()
            },
            "category_oov_levels": dict(self.category_oov_levels_),
        }
        # Fail here with a focused message rather than later in an experiment
        # manifest writer.
        json.dumps(state, allow_nan=False)
        return state

    @classmethod
    def from_dict(cls, state: Mapping[str, Any]) -> "MixedFeatureSpace":
        """Restore a fitted feature space produced by :meth:`to_dict`."""

        version = int(state.get("version", -1))
        if version not in {1, cls.STATE_VERSION}:
            raise ValueError("Unsupported MixedFeatureSpace state version.")
        instance = cls(
            state["feature_types"],
            strict_unknown=bool(state.get("strict_unknown", True)),
        )
        feature_names = tuple(state["feature_names"])
        if set(feature_names) != set(instance.feature_types):
            raise ValueError("Serialized feature names and feature types do not match.")
        instance.feature_names_ = feature_names
        instance.numeric_features_ = tuple(
            feature
            for feature in feature_names
            if instance.feature_types[feature] in NUMERIC_FEATURE_TYPES
        )
        instance.categorical_features_ = tuple(
            feature
            for feature in feature_names
            if instance.feature_types[feature] in CATEGORICAL_FEATURE_TYPES
        )
        ordered_categories = state.get("categorical_ordered", {})
        instance.feature_dtypes_ = {}
        for feature in feature_names:
            dtype_name = state["feature_dtypes"][feature]
            if dtype_name == "category":
                instance.feature_dtypes_[feature] = CategoricalDtype(
                    categories=state["category_levels"][feature],
                    ordered=bool(ordered_categories.get(feature, False)),
                )
            else:
                instance.feature_dtypes_[feature] = cls._parse_dtype(dtype_name)
        instance.numeric_min_ = {
            feature: float(state["numeric_min"][feature])
            for feature in instance.numeric_features_
        }
        instance.numeric_max_ = {
            feature: float(state["numeric_max"][feature])
            for feature in instance.numeric_features_
        }
        instance.numeric_median_ = {
            feature: float(state["numeric_median"][feature])
            for feature in instance.numeric_features_
        }
        instance.category_levels_ = {
            feature: tuple(state["category_levels"][feature])
            for feature in instance.categorical_features_
        }
        instance.category_modes_ = {
            feature: state["category_modes"][feature]
            for feature in instance.categorical_features_
        }
        serialized_oov = state.get("category_oov_levels", {})
        instance.category_oov_levels_ = {
            feature: str(
                serialized_oov.get(
                    feature,
                    cls._reserved_oov_level(instance.category_levels_[feature]),
                )
            )
            for feature in instance.categorical_features_
        }
        instance.category_model_levels_ = {
            feature: (
                *instance.category_levels_[feature],
                instance.category_oov_levels_[feature],
            )
            for feature in instance.categorical_features_
        }
        if instance.numeric_features_:
            endpoints = pd.DataFrame(
                [instance.numeric_min_, instance.numeric_max_],
                columns=instance.numeric_features_,
            )
            instance.scaler_ = MinMaxScaler().fit(endpoints)
        else:
            instance.scaler_ = None
        instance.n_features_in_ = len(feature_names)
        return instance

    def _prepare_frame(
        self,
        frame: pd.DataFrame,
        *,
        name: str,
        fitted: bool,
    ) -> pd.DataFrame:
        if not isinstance(frame, pd.DataFrame):
            raise TypeError(f"{name} must be a pandas DataFrame.")
        if frame.empty:
            raise ValueError(f"{name} must contain at least one row.")
        if not frame.columns.is_unique:
            raise ValueError(f"{name} must have uniquely named columns.")
        if not all(isinstance(column, str) for column in frame.columns):
            raise TypeError(f"{name} column names must be strings.")

        expected = self.feature_names_ if fitted else tuple(frame.columns)
        missing = [feature for feature in expected if feature not in frame.columns]
        extra = [feature for feature in frame.columns if feature not in expected]
        if missing or extra:
            raise ValueError(
                f"{name} columns do not match the feature schema; "
                f"missing={missing}, extra={extra}."
            )
        if not fitted and set(frame.columns) != set(self.feature_types):
            missing = [
                feature
                for feature in frame.columns
                if feature not in self.feature_types
            ]
            extra = [
                feature
                for feature in self.feature_types
                if feature not in frame.columns
            ]
            raise ValueError(
                "feature_types must describe every fitted feature exactly; "
                f"missing declarations={missing}, extra declarations={extra}."
            )
        return frame.loc[:, expected].copy()

    def _numeric_block(
        self,
        frame: pd.DataFrame,
        features: tuple[str, ...],
        *,
        check_integer: bool,
        allow_nonfinite: bool,
    ) -> pd.DataFrame:
        if not features:
            return pd.DataFrame(index=frame.index)
        try:
            numeric = frame.loc[:, features].apply(pd.to_numeric, errors="raise")
        except (TypeError, ValueError) as exc:
            raise ValueError("Numeric features must contain numeric values.") from exc
        values = numeric.to_numpy(dtype=float)
        if not allow_nonfinite and not np.isfinite(values).all():
            raise ValueError(
                "Numeric features cannot contain missing or infinite values."
            )
        if check_integer:
            for feature in features:
                values = numeric[feature].to_numpy(dtype=float)
                if self.feature_types[feature] == "integer" and not np.all(
                    np.isclose(values, np.rint(values))
                ):
                    raise ValueError(
                        f"Feature {feature!r} is declared integer but contains "
                        "non-integer values."
                    )
        return numeric.astype(float)

    def _prepare_numeric_input(
        self,
        frame: pd.DataFrame,
        *,
        name: str,
    ) -> pd.DataFrame:
        if not isinstance(frame, pd.DataFrame):
            raise TypeError(f"{name} must be a pandas DataFrame.")
        expected = self.numeric_features_
        missing = [feature for feature in expected if feature not in frame.columns]
        extra = [feature for feature in frame.columns if feature not in expected]
        if missing or extra:
            raise ValueError(
                f"{name} columns must match numeric features exactly; "
                f"missing={missing}, extra={extra}."
            )
        if frame.empty:
            return frame.loc[:, expected].copy()
        try:
            return frame.loc[:, expected].apply(pd.to_numeric, errors="raise")
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} must contain numeric values.") from exc

    def _check_is_fitted(self) -> None:
        if not hasattr(self, "feature_names_"):
            raise RuntimeError("MixedFeatureSpace must be fitted before use.")

    @staticmethod
    def _deterministic_levels(series: pd.Series) -> tuple[Any, ...]:
        values = [
            value.item() if isinstance(value, np.generic) else value
            for value in pd.unique(series.dropna())
        ]
        for value in values:
            try:
                hash(value)
            except TypeError as exc:
                raise TypeError(
                    "Categorical levels must be hashable scalar values."
                ) from exc

        if isinstance(series.dtype, CategoricalDtype):
            observed = set(values)
            ordered = [
                value.item() if isinstance(value, np.generic) else value
                for value in series.cat.categories
                if value in observed
            ]
            return tuple(ordered)
        return tuple(sorted(values, key=MixedFeatureSpace._category_sort_key))

    @staticmethod
    def _category_sort_key(value: Any) -> tuple[str, str, str]:
        value_type = type(value)
        return (value_type.__module__, value_type.__qualname__, repr(value))

    @staticmethod
    def _reserved_oov_level(levels: tuple[Any, ...]) -> str:
        """Return a deterministic string token absent from training levels."""

        observed = set(levels)
        candidate = OOV_CATEGORY_PREFIX
        suffix = 1
        while candidate in observed:
            candidate = f"{OOV_CATEGORY_PREFIX}_{suffix}"
            suffix += 1
        return candidate

    @staticmethod
    def _deterministic_mode(series: pd.Series, levels: tuple[Any, ...]) -> Any:
        counts = series.value_counts(dropna=True, sort=False)
        maximum = int(counts.max())
        winners = set(counts[counts == maximum].index.tolist())
        return next(level for level in levels if level in winners)

    @staticmethod
    def _broadcast(values: np.ndarray, length: int) -> np.ndarray:
        if len(values) == length:
            return values
        return np.repeat(values, length)

    @staticmethod
    def _as_frame(value: pd.DataFrame | pd.Series, *, name: str) -> pd.DataFrame:
        if isinstance(value, pd.Series):
            return value.to_frame().T
        if isinstance(value, pd.DataFrame):
            return value
        raise TypeError(f"{name} must be a pandas DataFrame or Series.")

    def _restore_numeric_dtype(self, series: pd.Series, feature: str) -> pd.Series:
        dtype = self.feature_dtypes_[feature]
        if self.feature_types[feature] != "integer":
            if is_float_dtype(dtype):
                try:
                    return series.astype(dtype)
                except (TypeError, ValueError, OverflowError):
                    pass
            return series.astype(float)
        if is_integer_dtype(dtype):
            try:
                return series.astype(dtype)
            except (TypeError, ValueError, OverflowError):
                pass
        return series.astype(float)

    def _restore_categorical_dtype(self, series: pd.Series, feature: str) -> pd.Series:
        dtype = self.feature_dtypes_[feature]
        if isinstance(dtype, CategoricalDtype):
            return pd.Series(
                pd.Categorical(
                    series,
                    categories=list(self.category_levels_[feature]),
                    ordered=dtype.ordered,
                ),
                index=series.index,
                name=series.name,
            )
        if is_bool_dtype(dtype):
            try:
                return series.astype(dtype)
            except (TypeError, ValueError):
                return series
        try:
            return series.astype(dtype)
        except (TypeError, ValueError):
            return series

    @staticmethod
    def _json_scalar(value: Any) -> str | int | float | bool | None:
        if isinstance(value, np.generic):
            value = value.item()
        if value is None or isinstance(value, (str, int, float, bool)):
            if isinstance(value, float) and not np.isfinite(value):
                raise TypeError("Non-finite categorical labels are not serializable.")
            return value
        raise TypeError(
            f"Category label {value!r} of type {type(value).__name__} is not "
            "JSON-serializable."
        )

    @staticmethod
    def _parse_dtype(value: str) -> Any:
        try:
            return pandas_dtype(value)
        except (TypeError, ValueError):
            return np.dtype("O")
