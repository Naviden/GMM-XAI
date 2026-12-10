"""Simple public interface for GMM-XAI explanations.

The :class:`GMMXAI` facade keeps the common workflow deliberately small while
retaining the lower-level Gaussian--categorical implementation for advanced
users.  It accepts an already-fitted tabular classifier, infers feature types
from a pandas background frame, and exposes all explanation modes through one
``explain`` method.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, ClassVar

import pandas as pd
from pandas.api.types import (
    is_bool_dtype,
    is_float_dtype,
    is_integer_dtype,
    is_numeric_dtype,
    is_object_dtype,
    is_string_dtype,
)

from .mixed_backend import MixedMixtureBackend
from .mixed_explainer import (
    MixedContrastiveExplanation,
    MixedCounterfactualExplanation,
    MixedGlobalExplanation,
    MixedGMMExplainer,
    MixedLocalExplanation,
)

ExplanationData = (
    MixedGlobalExplanation
    | MixedLocalExplanation
    | MixedContrastiveExplanation
    | MixedCounterfactualExplanation
)


@dataclass(frozen=True)
class Explanation:
    """One structured GMM-XAI explanation and its deterministic text.

    ``data`` is the complete mode-specific result object.  Printing the
    wrapper returns the human-readable text, which keeps notebooks concise
    without discarding the underlying tables.
    """

    mode: str
    text: str
    data: ExplanationData

    def __str__(self) -> str:
        return self.text


def infer_feature_types(frame: pd.DataFrame) -> dict[str, str]:
    """Infer GMM-XAI feature roles from a pandas DataFrame.

    Strings, objects, and pandas categoricals are categorical.  Boolean and
    two-level integer columns are binary; other integers remain integer and
    floating-point columns are continuous.  Users should override
    integer-coded nominal variables explicitly.
    """

    if not isinstance(frame, pd.DataFrame):
        raise TypeError("frame must be a pandas DataFrame.")
    if frame.empty:
        raise ValueError("frame must contain at least one observation.")
    if frame.columns.has_duplicates:
        raise ValueError("frame columns must be unique.")
    if not all(isinstance(column, str) for column in frame.columns):
        raise TypeError("frame column names must be strings.")

    inferred: dict[str, str] = {}
    for feature in frame.columns:
        series = frame[feature]
        dtype = series.dtype
        if is_bool_dtype(dtype):
            role = "binary"
        elif (
            is_object_dtype(dtype)
            or is_string_dtype(dtype)
            or isinstance(dtype, pd.CategoricalDtype)
        ):
            role = "categorical"
        elif is_integer_dtype(dtype):
            role = "binary" if series.nunique(dropna=True) <= 2 else "integer"
        elif is_float_dtype(dtype) or is_numeric_dtype(dtype):
            role = "continuous"
        else:
            role = "categorical"
        inferred[str(feature)] = role
    return inferred


class GMMXAI:
    """Easy-to-use facade for global and instance-level GMM-XAI explanations.

    Parameters
    ----------
    model:
        A fitted classifier accepting the raw pandas columns in ``predict``.
        A scikit-learn pipeline is the most convenient choice for mixed data.
    feature_types:
        Optional overrides mapping feature names to ``continuous``,
        ``integer``, ``binary``, or ``categorical``.  Other roles are inferred
        during ``fit``.
    sample_size:
        Number of observations generated for every black-box-predicted class.
    n_components:
        ``"auto"`` selects one through ``max_components`` by BIC.  Supplying
        a positive integer fixes the mixture size.
    audience:
        Default deterministic text style: ``"Technical"`` or ``"Layperson"``.

    Examples
    --------
    >>> explainer = GMMXAI(model).fit(X_train)
    >>> explanation = explainer.explain(X_test.iloc[0])
    >>> print(explanation)
    """

    _MODES: ClassVar[set[str]] = {
        "global",
        "local",
        "contrastive",
        "counterfactual",
    }

    def __init__(
        self,
        model: Any,
        *,
        feature_types: Mapping[str, str] | None = None,
        sample_size: int = 1_000,
        n_components: str | int = "auto",
        max_components: int = 10,
        random_state: int = 42,
        importance: str = "behavioral",
        audience: str = "Technical",
        covariance_type: str = "diag",
        n_init: int = 5,
    ) -> None:
        if feature_types is not None and not isinstance(feature_types, Mapping):
            raise TypeError("feature_types must be a mapping or None.")
        if n_components != "auto" and (
            not isinstance(n_components, int) or isinstance(n_components, bool)
        ):
            raise TypeError("n_components must be 'auto' or a positive integer.")
        if isinstance(n_components, int) and n_components < 1:
            raise ValueError("n_components must be positive.")
        normalized_audience = str(audience).strip().title()
        if normalized_audience not in {"Technical", "Layperson"}:
            raise ValueError("audience must be 'Technical' or 'Layperson'.")

        self.model = model
        self.feature_types = None if feature_types is None else dict(feature_types)
        self.sample_size = int(sample_size)
        self.n_components = n_components
        self.max_components = int(max_components)
        self.random_state = int(random_state)
        self.importance = str(importance)
        self.audience = normalized_audience
        self.covariance_type = covariance_type
        self.n_init = int(n_init)
        self._is_fitted = False

    def fit(
        self,
        X_background: pd.DataFrame,
        *,
        X_evaluation: pd.DataFrame | None = None,
    ) -> GMMXAI:
        """Fit the black-box-induced class representation and return ``self``."""

        feature_types = infer_feature_types(X_background)
        if self.feature_types:
            unknown = sorted(set(self.feature_types) - set(feature_types))
            if unknown:
                raise ValueError(f"feature_types contains unknown columns: {unknown}.")
            feature_types.update(self.feature_types)
        backend = MixedMixtureBackend(
            covariance_type=self.covariance_type,
            n_init=self.n_init,
        )
        fixed_components = (
            None if self.n_components == "auto" else int(self.n_components)
        )
        self.explainer_ = MixedGMMExplainer(
            self.model,
            feature_types=feature_types,
            backend=backend,
            sample_size_per_class=self.sample_size,
            max_components=self.max_components,
            fixed_components=fixed_components,
            random_state=self.random_state,
            importance_mode=self.importance,
        ).fit(X_background, X_evaluation=X_evaluation)
        self.feature_types_ = self.explainer_.feature_types_.copy()
        self.classes_ = self.explainer_.classes_.copy()
        self.timings_ = dict(self.explainer_.timings_)
        self._is_fitted = True
        return self

    def explain(
        self,
        instance: pd.DataFrame | pd.Series | None = None,
        *,
        mode: str = "local",
        foil_class: Any | None = None,
        target_class: Any | None = None,
        audience: str | None = None,
        top_features: int = 3,
    ) -> Explanation:
        """Generate one explanation through a single mode-selecting method."""

        self._require_fitted()
        normalized_mode = str(mode).strip().casefold().replace("-", "_")
        aliases = {"plain_fact": "local", "local_plain_fact": "local"}
        normalized_mode = aliases.get(normalized_mode, normalized_mode)
        if normalized_mode not in self._MODES:
            allowed = ", ".join(sorted(self._MODES))
            raise ValueError(f"mode must be one of: {allowed}.")
        selected_audience = (
            self.audience if audience is None else str(audience).strip().title()
        )

        if normalized_mode == "global":
            data = self.explainer_.explain_global()
            text = self.explainer_.explain_global_text(
                top_features=top_features,
                audience=selected_audience,
            )
        else:
            if instance is None:
                raise ValueError(f"instance is required for {normalized_mode!r} mode.")
            if normalized_mode == "local":
                data = self.explainer_.explain_local(instance)
                text = self.explainer_.explain_local_text(
                    data,
                    top_features=top_features,
                    audience=selected_audience,
                )
            elif normalized_mode == "contrastive":
                data = self.explainer_.explain_contrastive(
                    instance,
                    foil_class=foil_class,
                )
                text = self.explainer_.explain_contrastive_text(
                    data,
                    top_features=top_features,
                    audience=selected_audience,
                )
            else:
                data = self.explainer_.explain_counterfactual(
                    instance,
                    target_class=target_class,
                )
                text = self.explainer_.explain_counterfactual_text(
                    data,
                    top_changes=top_features,
                    audience=selected_audience,
                )
        return Explanation(mode=normalized_mode, text=text, data=data)

    def explain_all(
        self,
        instance: pd.DataFrame | pd.Series,
        *,
        audience: str | None = None,
        top_features: int = 3,
    ) -> dict[str, Explanation]:
        """Return all four explanation modes from one fitted representation."""

        results = {
            "global": self.explain(
                mode="global",
                audience=audience,
                top_features=top_features,
            ),
        }
        results.update(
            {
                mode: self.explain(
                    instance,
                    mode=mode,
                    audience=audience,
                    top_features=top_features,
                )
                for mode in ("local", "contrastive", "counterfactual")
            }
        )
        return results

    def _require_fitted(self) -> None:
        if not self._is_fitted:
            raise RuntimeError("Call fit(X_background) before requesting explanations.")


__all__ = ["GMMXAI", "Explanation", "infer_feature_types"]
