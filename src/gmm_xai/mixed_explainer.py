"""Explanations for classifiers trained on mixed tabular data.

This module keeps nominal variables in their original representation.  A
black-box classifier can therefore be an ordinary scikit-learn pipeline that
encodes strings internally, while the explanation layer fits one
Gaussian--categorical mixture to the observations assigned to each predicted
class.  Numeric and categorical variables are always reported at their
original feature granularity.

The module intentionally contains no plotting code.  Its data classes expose
the summaries needed by a user interface or a publication figure without
forcing one visual grammar on categorical variables.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import logging
import time
from typing import Any, Mapping

import numpy as np
import pandas as pd

from .feature_space import (
    CATEGORICAL_FEATURE_TYPES,
    NUMERIC_FEATURE_TYPES,
    MixedFeatureSpace,
)
from .mixed_backend import MixedBackendResult, MixedMixtureBackend


LOGGER = logging.getLogger(__name__)


def _is_layperson(audience: str) -> bool:
    normalized = str(audience).strip().casefold()
    if normalized not in {"technical", "layperson"}:
        raise ValueError("audience must be either 'Technical' or 'Layperson'.")
    return normalized == "layperson"


@dataclass(frozen=True)
class MixedGlobalExplanation:
    """Class-conditional numeric and categorical summaries."""

    numeric_summary: pd.DataFrame
    categorical_summary: pd.DataFrame
    profiles: pd.DataFrame
    elapsed_seconds: float


@dataclass(frozen=True)
class MixedLocalExplanation:
    """One local plain-fact comparison with all predicted-class profiles."""

    query: pd.Series
    predicted_class: Any
    closest_profile_class: Any
    distances: pd.DataFrame
    contributions: pd.DataFrame
    profiles: pd.DataFrame
    elapsed_seconds: float


@dataclass(frozen=True)
class MixedContrastiveExplanation:
    """Feature-level answer to why fact class P rather than foil class Q."""

    query: pd.Series
    fact_class: Any
    foil_class: Any
    fact_similarity_percent: float
    foil_similarity_percent: float
    differences: pd.DataFrame
    elapsed_seconds: float


@dataclass(frozen=True)
class MixedCounterfactualExplanation:
    """Nearest valid finite-search counterfactual from a target mixture."""

    query: pd.Series
    factual_class: Any
    target_class: Any
    counterfactual: pd.Series
    target_probability: float | None
    weighted_distance: float
    changed_features: int
    candidate_count: int
    valid_candidate_count: int
    changes: pd.DataFrame
    elapsed_seconds: float


class MixedGMMExplainer:
    """Explain a fitted classifier using Gaussian--categorical mixtures.

    Parameters
    ----------
    model:
        Fitted black-box classifier.  It must accept the *raw* pandas frame in
        ``predict``; a preprocessing/classifier pipeline is the usual choice.
    feature_types:
        Mapping from every raw feature to ``continuous``, ``integer``,
        ``binary``, or ``categorical``.
    importance_mode:
        ``"behavioral"`` measures the average change in black-box outputs
        after permuting each raw feature.  ``"uniform"`` gives every original
        feature equal weight.  Encoded dummy columns are never weighted
        separately.

    Notes
    -----
    Class-conditional mixtures are fitted to groups induced by
    ``model.predict(X_background)``.  The explanations consequently describe
    black-box behaviour rather than agreement with ground-truth labels.
    """

    def __init__(
        self,
        model: Any,
        *,
        feature_types: Mapping[str, str],
        backend: MixedMixtureBackend | None = None,
        sample_size_per_class: int = 1_000,
        max_components: int = 10,
        fixed_components: int | None = None,
        random_state: int = 42,
        importance_mode: str = "behavioral",
        importance_repeats: int = 10,
        interval: tuple[float, float] = (0.025, 0.975),
    ) -> None:
        if not isinstance(feature_types, Mapping) or not feature_types:
            raise ValueError("feature_types must be a non-empty mapping.")
        if sample_size_per_class < 10:
            raise ValueError("sample_size_per_class must be at least 10.")
        if max_components < 1:
            raise ValueError("max_components must be at least 1.")
        if fixed_components is not None and fixed_components < 1:
            raise ValueError("fixed_components must be at least 1 when supplied.")
        if importance_mode not in {"behavioral", "uniform"}:
            raise ValueError("importance_mode must be 'behavioral' or 'uniform'.")
        if importance_repeats < 1:
            raise ValueError("importance_repeats must be at least 1.")
        if not (0.0 <= interval[0] < 0.5 < interval[1] <= 1.0):
            raise ValueError("interval must straddle 0.5 and remain within [0, 1].")

        self.model = model
        self.feature_types = dict(feature_types)
        self.backend = backend or MixedMixtureBackend()
        self.sample_size_per_class = int(sample_size_per_class)
        self.max_components = int(max_components)
        self.fixed_components = fixed_components
        self.random_state = int(random_state)
        self.importance_mode = importance_mode
        self.importance_repeats = int(importance_repeats)
        self.interval = (float(interval[0]), float(interval[1]))
        self._is_fitted = False

    def fit(
        self,
        X_background: pd.DataFrame,
        *,
        X_evaluation: pd.DataFrame | None = None,
    ) -> "MixedGMMExplainer":
        """Fit the feature space and per-predicted-class mixture models."""

        total_started = time.perf_counter()
        background = self._validate_frame(X_background, name="X_background")
        if not hasattr(self.model, "predict"):
            raise TypeError("model must expose a predict method.")

        self.feature_names_ = list(background.columns)
        if set(self.feature_types) != set(self.feature_names_):
            missing = [name for name in self.feature_names_ if name not in self.feature_types]
            extra = [name for name in self.feature_types if name not in self.feature_names_]
            raise ValueError(
                "feature_types must describe every background feature exactly; "
                f"missing={missing}, extra={extra}."
            )
        # Canonicalise mapping order to the source table.
        self.feature_types_ = {
            feature: self.feature_types[feature] for feature in self.feature_names_
        }
        # Explanation/evaluation rows may legitimately contain a category
        # absent from the background subset (especially under low-background
        # ablations).  Keep the support training-only and map such values to a
        # pre-reserved OOV token in explanation geometry.  The raw frame still
        # goes to the black box unchanged.
        self.feature_space_ = MixedFeatureSpace(
            self.feature_types_, strict_unknown=False
        ).fit(background)
        self.background_ = background.copy()

        prediction_started = time.perf_counter()
        predictions = np.asarray(self.model.predict(background), dtype=object)
        if predictions.ndim != 1 or len(predictions) != len(background):
            raise ValueError("model.predict must return one label per observation.")
        self.prediction_seconds_ = time.perf_counter() - prediction_started

        classes = self._ordered_observed_classes(predictions)
        if len(classes) < 2:
            raise ValueError(
                "The background data must contain predictions from at least two classes."
            )
        counts = pd.Series(predictions, dtype=object).value_counts(sort=False)
        sparse = {
            label: int(counts.get(label, 0))
            for label in classes
            if int(counts.get(label, 0)) < 3
        }
        if sparse:
            raise ValueError(
                "Each predicted class needs at least three background observations; "
                f"insufficient classes: {sparse}."
            )
        self.classes_ = np.asarray(classes, dtype=object)
        self.class_to_id_ = {label: index for index, label in enumerate(classes)}
        self.id_to_class_ = {index: label for label, index in self.class_to_id_.items()}

        importance_started = time.perf_counter()
        if self.importance_mode == "uniform":
            importance = pd.Series(1.0, index=self.feature_names_, dtype=float)
            self.importance_source_ = "uniform weighting"
        else:
            evaluation = (
                background
                if X_evaluation is None
                else self._validate_frame(
                    X_evaluation,
                    name="X_evaluation",
                    expected_columns=self.feature_names_,
                )
            )
            self.feature_space_.validate(evaluation)
            importance = self._behavioral_importance(evaluation)
            self.importance_source_ = "label-free behavioral permutation importance"
        importance = importance.abs().astype(float)
        if not np.isfinite(importance.to_numpy()).all() or np.isclose(
            float(importance.sum()), 0.0
        ):
            importance = pd.Series(1.0, index=self.feature_names_, dtype=float)
            self.importance_source_ += "; uniform fallback because all magnitudes were zero"
        self.feature_importance_ = importance
        self.importance_weights_ = importance / float(importance.sum())
        self.importance_seconds_ = time.perf_counter() - importance_started

        # Fit the Gaussian block on the same training-derived [0, 1] scale
        # used by the explanation geometry, while categorical columns retain
        # their original labels.  This keeps component selection from being
        # governed by arbitrary numeric units.
        represented_background = self.feature_space_.transform(background)
        backend_input = pd.DataFrame(index=background.index)
        for feature in self.feature_names_:
            if feature in self.feature_space_.numeric_features_:
                backend_input[feature] = represented_background.numeric[feature]
            else:
                backend_input[feature] = represented_background.categorical[feature]
        backend_input["class_id"] = [self.class_to_id_[label] for label in predictions]
        self.backend_result_: MixedBackendResult = self.backend.fit_sample(
            backend_input,
            feature_types=self.feature_types_,
            sample_size_per_class=self.sample_size_per_class,
            max_components=self.max_components,
            fixed_components=self.fixed_components,
            random_state=self.random_state,
        )
        self.backend_result_ = self._add_oov_posterior_predictive_mass(
            self.backend_result_
        )

        backend_samples = self.backend_result_.samples.copy()
        expected = [*self.feature_names_, "class_id", "component"]
        if list(backend_samples.columns) != expected:
            raise RuntimeError(
                "Mixed backend returned unexpected sample columns: "
                f"{list(backend_samples.columns)!r}."
            )
        backend_samples["class_id"] = backend_samples["class_id"].astype(int)
        backend_samples["component"] = backend_samples["component"].astype(int)
        self.samples_backend_space_ = backend_samples.copy()

        raw_features = pd.DataFrame(index=backend_samples.index)
        if self.feature_space_.numeric_features_:
            raw_numeric = self.feature_space_.inverse_numeric(
                backend_samples.loc[:, self.feature_space_.numeric_features_],
                project=False,
            )
        else:
            raw_numeric = pd.DataFrame(index=backend_samples.index)
        for feature in self.feature_names_:
            if feature in self.feature_space_.numeric_features_:
                raw_features[feature] = raw_numeric[feature]
            else:
                raw_features[feature] = backend_samples[feature]
        self.samples_raw_ = raw_features.copy()
        self.samples_raw_["class_id"] = backend_samples["class_id"].to_numpy(dtype=int)
        self.samples_raw_["component"] = backend_samples["component"].to_numpy(dtype=int)
        repaired_features = self.feature_space_.repair_samples(
            raw_features.loc[:, self.feature_names_]
        )
        self.feature_space_.validate_samples(repaired_features)
        self.samples_ = repaired_features.copy()
        self.samples_["class_id"] = backend_samples["class_id"].to_numpy(dtype=int)
        self.samples_["component"] = backend_samples["component"].to_numpy(dtype=int)
        self.components_ = self.backend_result_.components.copy()
        self.model_selection_ = self.backend_result_.model_selection.copy()
        self.model_selection_["class_label"] = self.model_selection_["class_id"].map(
            self.id_to_class_
        )

        summary_started = time.perf_counter()
        (
            self.numeric_summary_,
            self.categorical_summary_,
            self.global_profiles_,
        ) = self._build_global_summaries()
        self.summary_seconds_ = time.perf_counter() - summary_started
        self.total_fit_seconds_ = time.perf_counter() - total_started
        self.timings_ = {
            "prediction_seconds": self.prediction_seconds_,
            "importance_seconds": self.importance_seconds_,
            "mixed_backend_seconds": self.backend_result_.elapsed_seconds,
            "summary_seconds": self.summary_seconds_,
            "total_fit_seconds": self.total_fit_seconds_,
        }
        self._is_fitted = True
        LOGGER.info("MixedGMMExplainer fit completed in %.3f seconds", self.total_fit_seconds_)
        return self

    def explain_global(self) -> MixedGlobalExplanation:
        """Return numeric intervals and categorical marginal probabilities."""

        self._require_fitted()
        started = time.perf_counter()
        return MixedGlobalExplanation(
            numeric_summary=self.numeric_summary_.copy(),
            categorical_summary=self.categorical_summary_.copy(),
            profiles=self.global_profiles_.copy(),
            elapsed_seconds=time.perf_counter() - started,
        )

    def explain_global_text(
        self,
        *,
        top_features: int = 3,
        audience: str = "Technical",
    ) -> str:
        """Describe global numeric and categorical profiles with templates."""

        self._require_fitted()
        if top_features < 1:
            raise ValueError("top_features must be positive.")
        layperson = _is_layperson(audience)
        selected = self._ordered_features()[:top_features]
        paragraphs = [
            (
                "Overall, these are the usual measurement and category patterns "
                "among examples receiving each model result."
                if layperson
                else "Global plain-fact explanation: each black-box output is "
                "summarized by a class-conditional Gaussian--categorical mixture."
            )
        ]
        for class_id, class_label in self.id_to_class_.items():
            class_text = self._format_value(class_label)
            details: list[str] = []
            for feature in selected:
                if self.feature_types_[feature] in NUMERIC_FEATURE_TYPES:
                    row = self.numeric_summary_.loc[
                        (self.numeric_summary_["class_id"] == class_id)
                        & (self.numeric_summary_["feature"] == feature)
                    ].iloc[0]
                    if layperson:
                        details.append(
                            f"{feature} is usually around {self._format_value(row['median'])}"
                        )
                    else:
                        details.append(
                            f"{feature} median {self._format_value(row['median'])} "
                            f"(central interval {self._format_value(row['lower'])}--"
                            f"{self._format_value(row['upper'])})"
                        )
                else:
                    rows = self.categorical_summary_.loc[
                        (self.categorical_summary_["class_id"] == class_id)
                        & (self.categorical_summary_["feature"] == feature)
                    ]
                    mode = rows.loc[rows["is_mode"]].iloc[0]
                    if layperson:
                        details.append(
                            f"{feature} is most often {self._format_value(mode['level'])} "
                            f"({100.0 * float(mode['probability']):.1f}% of this pattern)"
                        )
                    else:
                        details.append(
                            f"{feature} mode {self._format_value(mode['level'])} with marginal "
                            f"probability {float(mode['probability']):.3f}"
                        )
            paragraphs.append(f"For {class_text}: " + "; ".join(details) + ".")
        paragraphs.append(
            (
                "These are patterns in the model's results, not rules saying that "
                "one change will cause a different result."
                if layperson
                else "The summaries describe black-box-induced associations and "
                "are neither calibrated class probabilities nor causal effects."
            )
        )
        return "\n\n".join(paragraphs)

    def explain_local(self, query: pd.DataFrame | pd.Series) -> MixedLocalExplanation:
        """Compare one query with every global mixed-data class profile."""

        self._require_fitted()
        started = time.perf_counter()
        query_frame = self._validate_query(query)
        query_values = query_frame.iloc[0].copy()
        predicted_class = self.model.predict(query_frame)[0]
        self._class_id(predicted_class, role="predicted")

        distance_rows: list[dict[str, Any]] = []
        contribution_rows: list[dict[str, Any]] = []
        for class_id, class_label in self.id_to_class_.items():
            dissimilarities, metadata = self._profile_dissimilarities(
                query_values, class_id
            )
            weighted_squared = self.importance_weights_ * dissimilarities.pow(2)
            squared_distance = float(weighted_squared.sum())
            distance = float(np.sqrt(max(squared_distance, 0.0)))
            distance_rows.append(
                {
                    "class_id": class_id,
                    "class_label": class_label,
                    "profile_distance": distance,
                    "squared_profile_distance": squared_distance,
                    "similarity_percent": self._similarity(distance),
                }
            )
            for feature in self.feature_names_:
                row = metadata[feature]
                contribution = float(weighted_squared.loc[feature])
                contribution_rows.append(
                    {
                        "class_id": class_id,
                        "class_label": class_label,
                        "feature": feature,
                        "feature_type": self.feature_types_[feature],
                        "query_value": query_values.loc[feature],
                        "profile_value": row["profile_value"],
                        "category_probability": row["category_probability"],
                        "feature_dissimilarity": float(dissimilarities.loc[feature]),
                        "importance_weight": float(self.importance_weights_.loc[feature]),
                        "weighted_squared_dissimilarity": contribution,
                        "share_of_squared_distance": (
                            contribution / squared_distance
                            if squared_distance > 0.0
                            else 0.0
                        ),
                    }
                )

        distances = pd.DataFrame(distance_rows).sort_values(
            ["profile_distance", "class_id"], kind="stable", ignore_index=True
        )
        return MixedLocalExplanation(
            query=query_values,
            predicted_class=predicted_class,
            closest_profile_class=distances.iloc[0]["class_label"],
            distances=distances,
            contributions=pd.DataFrame(contribution_rows),
            profiles=self.global_profiles_.copy(),
            elapsed_seconds=time.perf_counter() - started,
        )

    def explain_local_text(
        self,
        explanation: MixedLocalExplanation,
        *,
        instance_label: str | int | None = None,
        top_features: int = 3,
        audience: str = "Technical",
    ) -> str:
        """Render a local plain-fact explanation without an LLM."""

        self._require_fitted()
        if top_features < 1:
            raise ValueError("top_features must be positive.")
        layperson = _is_layperson(audience)
        subject = "This instance" if instance_label is None else f"Instance {instance_label}"
        fact = explanation.predicted_class
        fact_text = self._format_value(fact)
        fact_row = explanation.distances.loc[
            explanation.distances["class_label"] == fact
        ].iloc[0]
        alternatives = explanation.distances.loc[
            explanation.distances["class_label"] != fact
        ].sort_values("profile_distance", kind="stable")
        comparison = f"Its profile similarity to {fact_text} is {float(fact_row['similarity_percent']):.1f}%"
        if not alternatives.empty:
            foil = alternatives.iloc[0]
            foil_text = self._format_value(foil["class_label"])
            comparison += (
                f", compared with {float(foil['similarity_percent']):.1f}% "
                f"for the closest alternative, {foil_text}"
            )
        comparison += "."

        fact_contributions = explanation.contributions.loc[
            explanation.contributions["class_label"] == fact
        ].copy()
        fact_contributions["match_strength"] = fact_contributions[
            "importance_weight"
        ] * (1.0 - fact_contributions["feature_dissimilarity"])
        strongest = fact_contributions.sort_values(
            ["match_strength", "feature"], ascending=[False, True], kind="stable"
        ).head(top_features)
        features = ", ".join(str(value) for value in strongest["feature"])
        category_text = self._categorical_local_evidence(
            fact_contributions, fact, layperson=layperson
        )
        if layperson:
            return (
                f"{subject} receives the model result {fact_text}. {comparison} "
                f"The strongest matching information comes from {features}."
                f"{category_text} The percentages describe resemblance to usual "
                "model-result patterns, not the model's confidence."
            )
        return (
            f"{subject} is classified by the black-box model as {fact_text}. "
            f"{comparison} The strongest importance-weighted profile matches are "
            f"{features}.{category_text} Numeric evidence uses normalized distance; "
            "categorical evidence uses one minus the class-profile probability of "
            "the observed level. Similarities are not prediction probabilities."
        )

    def explain_contrastive(
        self,
        query: pd.DataFrame | pd.Series,
        *,
        foil_class: Any | None = None,
    ) -> MixedContrastiveExplanation:
        """Explain why the predicted fact P rather than a selected foil Q."""

        self._require_fitted()
        started = time.perf_counter()
        query_frame = self._validate_query(query)
        query_values = query_frame.iloc[0].copy()
        fact_class = self.model.predict(query_frame)[0]
        fact_id = self._class_id(fact_class, role="fact")

        fact_dissimilarities, fact_metadata = self._profile_dissimilarities(
            query_values, fact_id
        )
        fact_squared = self.importance_weights_ * fact_dissimilarities.pow(2)
        if foil_class is None:
            candidates: list[tuple[float, int, Any]] = []
            for class_id, class_label in self.id_to_class_.items():
                if self._labels_equal(class_label, fact_class):
                    continue
                dissimilarities, _ = self._profile_dissimilarities(query_values, class_id)
                distance = float(
                    np.sqrt((self.importance_weights_ * dissimilarities.pow(2)).sum())
                )
                candidates.append((distance, class_id, class_label))
            _, foil_id, foil_class = min(candidates, key=lambda value: (value[0], value[1]))
        else:
            if self._labels_equal(foil_class, fact_class):
                raise ValueError("foil_class must differ from the factual class.")
            foil_id = self._class_id(foil_class, role="foil")

        foil_dissimilarities, foil_metadata = self._profile_dissimilarities(
            query_values, foil_id
        )
        foil_squared = self.importance_weights_ * foil_dissimilarities.pow(2)
        rows: list[dict[str, Any]] = []
        for feature in self.feature_names_:
            advantage = float(foil_squared.loc[feature] - fact_squared.loc[feature])
            if advantage > 1e-12:
                effect = f"Supports {fact_class} over {foil_class}"
            elif advantage < -1e-12:
                effect = f"Supports {foil_class} over {fact_class}"
            else:
                effect = "Neutral"
            rows.append(
                {
                    "feature": feature,
                    "feature_type": self.feature_types_[feature],
                    "query_value": query_values.loc[feature],
                    "fact_profile_value": fact_metadata[feature]["profile_value"],
                    "foil_profile_value": foil_metadata[feature]["profile_value"],
                    "fact_category_probability": fact_metadata[feature][
                        "category_probability"
                    ],
                    "foil_category_probability": foil_metadata[feature][
                        "category_probability"
                    ],
                    "importance_weight": float(self.importance_weights_.loc[feature]),
                    "fact_dissimilarity": float(fact_dissimilarities.loc[feature]),
                    "foil_dissimilarity": float(foil_dissimilarities.loc[feature]),
                    "fact_weighted_squared_distance": float(fact_squared.loc[feature]),
                    "foil_weighted_squared_distance": float(foil_squared.loc[feature]),
                    "contrastive_advantage": advantage,
                    "absolute_advantage": abs(advantage),
                    "effect": effect,
                }
            )
        differences = pd.DataFrame(rows).sort_values(
            ["absolute_advantage", "feature"],
            ascending=[False, True],
            kind="stable",
            ignore_index=True,
        )
        fact_distance = float(np.sqrt(max(float(fact_squared.sum()), 0.0)))
        foil_distance = float(np.sqrt(max(float(foil_squared.sum()), 0.0)))
        return MixedContrastiveExplanation(
            query=query_values,
            fact_class=fact_class,
            foil_class=foil_class,
            fact_similarity_percent=self._similarity(fact_distance),
            foil_similarity_percent=self._similarity(foil_distance),
            differences=differences,
            elapsed_seconds=time.perf_counter() - started,
        )

    def explain_contrastive_text(
        self,
        explanation: MixedContrastiveExplanation,
        *,
        top_features: int = 3,
        audience: str = "Technical",
    ) -> str:
        """Render a contrastive fact-versus-foil explanation with templates."""

        if top_features < 1:
            raise ValueError("top_features must be positive.")
        layperson = _is_layperson(audience)
        fact = explanation.fact_class
        foil = explanation.foil_class
        fact_text = self._format_value(fact)
        foil_text = self._format_value(foil)
        supportive = explanation.differences.loc[
            explanation.differences["contrastive_advantage"] > 0
        ].head(top_features)
        details: list[str] = []
        for row in supportive.itertuples(index=False):
            if row.feature_type in CATEGORICAL_FEATURE_TYPES:
                details.append(
                    f"{row.feature}={row.query_value!r} occurs with profile "
                    f"probability {float(row.fact_category_probability):.3f} for "
                    f"{fact_text} versus {float(row.foil_category_probability):.3f} for {foil_text}"
                )
            else:
                details.append(
                    f"{row.feature}={self._format_value(row.query_value)} is closer "
                    f"to the {fact_text} median than to the {foil_text} median"
                )
        evidence = "; ".join(details) if details else "no individual feature favors the fact profile"
        if layperson:
            evidence = evidence.replace("profile probability", "usual frequency")
            return (
                f"Why {fact_text} instead of {foil_text}? The model returned {fact_text}. Its "
                f"measurements and categories match the usual {fact_text} pattern by "
                f"{explanation.fact_similarity_percent:.1f}% and the {foil_text} pattern "
                f"by {explanation.foil_similarity_percent:.1f}%. The clearest "
                f"differences are: {evidence}. This pattern comparison is not a "
                "causal claim."
            )
        return (
            f"Why {fact_text} rather than {foil_text}? The mixed GMM profile similarities are "
            f"{explanation.fact_similarity_percent:.1f}% and "
            f"{explanation.foil_similarity_percent:.1f}%, respectively. The "
            f"strongest importance-weighted contrastive evidence is: {evidence}. "
            "Categorical evidence is evaluated at the query's observed level; "
            "the result is associative rather than causal."
        )

    def explain_counterfactual(
        self,
        query: pd.DataFrame | pd.Series,
        *,
        target_class: Any | None = None,
    ) -> MixedCounterfactualExplanation:
        """Find the nearest target-valid generated mixed-data candidate."""

        self._require_fitted()
        started = time.perf_counter()
        query_frame = self._validate_query(query)
        query_values = query_frame.iloc[0].copy()
        factual_class = self.model.predict(query_frame)[0]
        self._class_id(factual_class, role="factual")
        if target_class is None:
            target_classes = [
                value for value in self.classes_ if not self._labels_equal(value, factual_class)
            ]
        else:
            if self._labels_equal(target_class, factual_class):
                raise ValueError("target_class must differ from the factual class.")
            self._class_id(target_class, role="target")
            target_classes = [target_class]

        best: tuple[float, int, int, Any, pd.DataFrame, pd.DataFrame] | None = None
        candidate_count = 0
        valid_candidate_count = 0
        for target_order, candidate_class in enumerate(target_classes):
            class_id = self._class_id(candidate_class, role="target")
            candidate_frame = self.samples_.loc[
                self.samples_["class_id"] == class_id, self.feature_names_
            ].reset_index(drop=True)
            candidate_count += len(candidate_frame)
            predictions = np.asarray(self.model.predict(candidate_frame), dtype=object)
            valid_mask = predictions == candidate_class
            valid_candidate_count += int(np.sum(valid_mask))
            if not bool(np.any(valid_mask)):
                continue
            valid = candidate_frame.loc[valid_mask].reset_index(drop=True)
            dissimilarities = self.feature_space_.per_feature_dissimilarity(
                query_values, valid
            ).reset_index(drop=True)
            weighted = dissimilarities.pow(2).mul(self.importance_weights_, axis=1)
            distances = np.sqrt(weighted.sum(axis=1).to_numpy(dtype=float))
            nearest = int(np.argmin(distances))
            candidate = (
                float(distances[nearest]),
                target_order,
                nearest,
                candidate_class,
                valid.iloc[[nearest]].copy(),
                dissimilarities.iloc[[nearest]].copy(),
            )
            if best is None or candidate[:3] < best[:3]:
                best = candidate

        if best is None:
            requested = "any alternative class" if target_class is None else repr(target_class)
            raise RuntimeError(
                "No generated candidate attained the requested black-box output "
                f"{requested}; increase sample_size_per_class or select another target."
            )
        distance, _, _, selected_target, selected_frame, selected_dissimilarity = best
        counterfactual = selected_frame.iloc[0].copy()
        self.feature_space_.validate_samples(selected_frame)

        target_probability: float | None = None
        if hasattr(self.model, "predict_proba"):
            model_classes = list(getattr(self.model, "classes_", self.classes_))
            positions = [
                index
                for index, value in enumerate(model_classes)
                if self._labels_equal(value, selected_target)
            ]
            if positions:
                target_probability = float(
                    np.asarray(self.model.predict_proba(selected_frame), dtype=float)[
                        0, positions[0]
                    ]
                )

        rows: list[dict[str, Any]] = []
        changed_count = 0
        for feature in self.feature_names_:
            factual_value = query_values.loc[feature]
            counterfactual_value = counterfactual.loc[feature]
            if self.feature_types_[feature] in NUMERIC_FEATURE_TYPES:
                changed = not bool(
                    np.isclose(
                        float(factual_value), float(counterfactual_value), atol=1e-9
                    )
                )
                raw_change: float | None = float(counterfactual_value) - float(factual_value)
                if raw_change > 0:
                    direction = "increase"
                elif raw_change < 0:
                    direction = "decrease"
                else:
                    direction = "unchanged"
            else:
                changed = not self._labels_equal(factual_value, counterfactual_value)
                raw_change = None
                direction = "change category" if changed else "unchanged"
            changed_count += int(changed)
            dissimilarity = float(selected_dissimilarity.iloc[0][feature])
            rows.append(
                {
                    "feature": feature,
                    "feature_type": self.feature_types_[feature],
                    "factual_value": factual_value,
                    "counterfactual_value": counterfactual_value,
                    "change": raw_change,
                    "direction": direction,
                    "changed": changed,
                    "feature_dissimilarity": dissimilarity,
                    "importance_weight": float(self.importance_weights_.loc[feature]),
                    "weighted_squared_change": float(
                        self.importance_weights_.loc[feature] * dissimilarity**2
                    ),
                }
            )
        changes = pd.DataFrame(rows).sort_values(
            ["changed", "weighted_squared_change", "feature"],
            ascending=[False, False, True],
            kind="stable",
            ignore_index=True,
        )
        return MixedCounterfactualExplanation(
            query=query_values,
            factual_class=factual_class,
            target_class=selected_target,
            counterfactual=counterfactual,
            target_probability=target_probability,
            weighted_distance=distance,
            changed_features=changed_count,
            candidate_count=candidate_count,
            valid_candidate_count=valid_candidate_count,
            changes=changes,
            elapsed_seconds=time.perf_counter() - started,
        )

    def explain_counterfactual_text(
        self,
        explanation: MixedCounterfactualExplanation,
        *,
        top_changes: int = 4,
        audience: str = "Technical",
    ) -> str:
        """Render a finite-search mixed counterfactual with templates."""

        if top_changes < 1:
            raise ValueError("top_changes must be positive.")
        layperson = _is_layperson(audience)
        selected = explanation.changes.loc[explanation.changes["changed"]].head(top_changes)
        details = [
            f"{row.feature} from {self._format_value(row.factual_value)} "
            f"to {self._format_value(row.counterfactual_value)}"
            for row in selected.itertuples(index=False)
        ]
        changes = "; ".join(details) if details else "no feature changes"
        factual_text = self._format_value(explanation.factual_class)
        target_text = self._format_value(explanation.target_class)
        if layperson:
            return (
                f"The model currently returns {factual_text}. The "
                f"closest generated example that returns {target_text} "
                f"changes {explanation.changed_features} fields: {changes}. "
                "Categories are changed only to values observed in the data. This "
                "is a nearby example, not advice or a causal claim."
            )
        return (
            f"The nearest target-valid Gaussian--categorical mixture candidate "
            f"changes {explanation.changed_features} features from "
            f"{factual_text} to {target_text}: {changes}. "
            f"Its importance-weighted mixed distance is "
            f"{explanation.weighted_distance:.3f}; "
            f"{explanation.valid_candidate_count} of "
            f"{explanation.candidate_count} generated candidates were target-valid. "
            "Categorical changes use exact support values and a mismatch cost."
        )

    def _build_global_summaries(
        self,
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        lower_q, upper_q = self.interval
        numeric_rows: list[dict[str, Any]] = []
        categorical_rows: list[dict[str, Any]] = []
        profile_rows: list[dict[str, Any]] = []

        backend_probabilities = self.backend_result_.categorical_probabilities
        for class_id, class_label in self.id_to_class_.items():
            class_samples = self.samples_.loc[self.samples_["class_id"] == class_id]
            profile: dict[str, Any] = {
                "class_id": class_id,
                "class_label": class_label,
            }
            if self.feature_space_.numeric_features_:
                represented = self.feature_space_.transform(
                    class_samples.loc[:, self.feature_names_]
                )
            else:
                represented = None
            for feature in self.feature_space_.numeric_features_:
                raw = pd.to_numeric(class_samples[feature]).to_numpy(dtype=float)
                normalized = represented.numeric[feature].to_numpy(dtype=float)
                median = float(np.median(raw))
                if self.feature_types_[feature] == "integer":
                    median = int(np.rint(median))
                profile[feature] = median
                numeric_rows.append(
                    {
                        "class_id": class_id,
                        "class_label": class_label,
                        "feature": feature,
                        "feature_type": self.feature_types_[feature],
                        "median": median,
                        "lower": float(np.quantile(raw, lower_q)),
                        "upper": float(np.quantile(raw, upper_q)),
                        "median_normalized": float(np.median(normalized)),
                        "lower_normalized": float(np.quantile(normalized, lower_q)),
                        "upper_normalized": float(np.quantile(normalized, upper_q)),
                    }
                )

            for feature in self.feature_space_.categorical_features_:
                levels = self.feature_space_.category_model_levels_[feature]
                probabilities: list[float] = []
                for level in levels:
                    rows = backend_probabilities.loc[
                        (backend_probabilities["class_id"] == class_id)
                        & (backend_probabilities["feature"] == feature)
                    ]
                    level_rows = rows.loc[
                        rows["level"].map(lambda value: self._labels_equal(value, level))
                    ]
                    probability = float(
                        (level_rows["weight"] * level_rows["probability"]).sum()
                    )
                    probabilities.append(probability)
                total = float(sum(probabilities))
                if total <= 0.0:
                    raise RuntimeError(
                        f"No categorical mass returned for {feature!r}, class {class_label!r}."
                    )
                probabilities = [value / total for value in probabilities]
                # OOV is a posterior-predictive fallback rather than a real
                # training category, so it is reported but cannot become a
                # user-facing class-profile mode.
                observed_count = len(self.feature_space_.category_levels_[feature])
                mode_index = int(
                    np.argmax(np.asarray(probabilities[:observed_count], dtype=float))
                )
                mode = levels[mode_index]
                profile[feature] = mode
                for level, probability in zip(levels, probabilities, strict=True):
                    categorical_rows.append(
                        {
                            "class_id": class_id,
                            "class_label": class_label,
                            "feature": feature,
                            "feature_type": self.feature_types_[feature],
                            "level": level,
                            "probability": probability,
                            "mode": mode,
                            "mode_probability": probabilities[mode_index],
                            "is_mode": self._labels_equal(level, mode),
                        }
                    )
            profile_rows.append(profile)

        numeric_columns = [
            "class_id",
            "class_label",
            "feature",
            "feature_type",
            "median",
            "lower",
            "upper",
            "median_normalized",
            "lower_normalized",
            "upper_normalized",
        ]
        categorical_columns = [
            "class_id",
            "class_label",
            "feature",
            "feature_type",
            "level",
            "probability",
            "mode",
            "mode_probability",
            "is_mode",
        ]
        return (
            pd.DataFrame(numeric_rows, columns=numeric_columns),
            pd.DataFrame(categorical_rows, columns=categorical_columns),
            pd.DataFrame(
                profile_rows,
                columns=["class_id", "class_label", *self.feature_names_],
            ),
        )

    def _profile_dissimilarities(
        self,
        query: pd.Series,
        class_id: int,
    ) -> tuple[pd.Series, dict[str, dict[str, Any]]]:
        profile_row = self.global_profiles_.loc[
            self.global_profiles_["class_id"] == class_id
        ].iloc[0]
        query_frame = query.to_frame().T.loc[:, self.feature_names_]
        profile_frame = pd.DataFrame(
            [{feature: profile_row[feature] for feature in self.feature_names_}],
            columns=self.feature_names_,
        )
        # Cast/profile repair restores training dtypes before transformation.
        profile_frame = self.feature_space_.repair_samples(profile_frame)
        query_representation = self.feature_space_.transform(query_frame)
        profile_representation = self.feature_space_.transform(profile_frame)
        values: dict[str, float] = {}
        metadata: dict[str, dict[str, Any]] = {}
        for feature in self.feature_space_.numeric_features_:
            difference = abs(
                float(query_representation.numeric.iloc[0][feature])
                - float(profile_representation.numeric.iloc[0][feature])
            )
            values[feature] = difference
            metadata[feature] = {
                "profile_value": profile_row[feature],
                "category_probability": np.nan,
            }
        categorical = self.categorical_summary_.loc[
            self.categorical_summary_["class_id"] == class_id
        ]
        for feature in self.feature_space_.categorical_features_:
            # Preserve query.loc[feature] in returned explanations, but use
            # the training-only encoded value for geometry.  Every unseen raw
            # label maps to the same reserved OOV level.
            query_level = query_representation.categorical.iloc[0][feature]
            rows = categorical.loc[categorical["feature"] == feature]
            matching = rows.loc[
                rows["level"].map(
                    lambda value: self._labels_equal(value, query_level)
                )
            ]
            if matching.empty:
                raise ValueError(
                    f"Query level {query_level!r} for {feature!r} is outside the "
                    "fitted categorical support."
                )
            probability = float(matching.iloc[0]["probability"])
            values[feature] = 1.0 - probability
            metadata[feature] = {
                "profile_value": profile_row[feature],
                "category_probability": probability,
            }
        return (
            pd.Series(values, index=self.feature_names_, dtype=float),
            metadata,
        )

    def _add_oov_posterior_predictive_mass(
        self,
        result: MixedBackendResult,
    ) -> MixedBackendResult:
        """Add a smoothed OOV outcome without changing model selection.

        Mixture fitting and BIC use observed training levels only.  After the
        selected model is fitted, this method expands each component's
        categorical posterior predictive distribution by one reserved OOV
        outcome under the backend's symmetric Dirichlet prior.  If a
        component has effective membership :math:`N_k`, ``L`` observed
        levels, and prior pseudo-count ``alpha``, the OOV probability is
        ``alpha / (N_k + alpha * (L + 1))``.  Existing probabilities are
        rescaled to the same denominator.  Evaluation labels are never read
        here and therefore cannot leak into the fitted vocabulary or BIC.
        """

        if not self.feature_space_.categorical_features_:
            return result
        alpha = float(self.backend.dirichlet_alpha)
        probabilities = result.categorical_probabilities.copy()
        appended: list[dict[str, Any]] = []
        for feature in self.feature_space_.categorical_features_:
            observed_levels = self.feature_space_.category_levels_[feature]
            oov_level = self.feature_space_.category_oov_levels_[feature]
            n_observed = len(observed_levels)
            for component_row in result.components.itertuples(index=False):
                class_id = component_row.class_id
                component = int(component_row.component)
                membership = float(component_row.effective_membership)
                mask = (
                    probabilities["class_id"].map(
                        lambda value: self._labels_equal(value, class_id)
                    )
                    & (probabilities["component"] == component)
                    & (probabilities["feature"] == feature)
                )
                if int(mask.sum()) != n_observed:
                    raise RuntimeError(
                        f"Unexpected categorical support for {feature!r}, "
                        f"class {class_id!r}, component {component}."
                    )
                old_denominator = membership + alpha * n_observed
                new_denominator = membership + alpha * (n_observed + 1)
                probabilities.loc[mask, "probability"] = (
                    probabilities.loc[mask, "probability"].to_numpy(dtype=float)
                    * old_denominator
                    / new_denominator
                )
                appended.append(
                    {
                        "class_id": class_id,
                        "component": component,
                        "weight": float(component_row.weight),
                        "feature": feature,
                        "level_index": n_observed,
                        "level": oov_level,
                        "probability": alpha / new_denominator,
                    }
                )
        probabilities = pd.concat(
            [probabilities, pd.DataFrame(appended, columns=probabilities.columns)],
            ignore_index=True,
        )
        probabilities = probabilities.sort_values(
            ["class_id", "component", "feature", "level_index"],
            kind="stable",
            ignore_index=True,
        )
        grouped = probabilities.groupby(
            ["class_id", "component", "feature"], observed=True
        )["probability"].sum()
        if not np.allclose(grouped.to_numpy(dtype=float), 1.0, atol=1e-10):
            raise RuntimeError("OOV categorical probabilities do not sum to one.")
        return replace(result, categorical_probabilities=probabilities)

    def _categorical_local_evidence(
        self,
        fact_contributions: pd.DataFrame,
        fact_class: Any,
        *,
        layperson: bool,
    ) -> str:
        categorical = fact_contributions.loc[
            fact_contributions["feature_type"].isin(CATEGORICAL_FEATURE_TYPES)
        ].copy()
        if categorical.empty:
            return ""
        categorical = categorical.sort_values(
            ["importance_weight", "feature"], ascending=[False, True], kind="stable"
        )
        row = categorical.iloc[0]
        probability = 100.0 * float(row["category_probability"])
        fact_text = self._format_value(fact_class)
        query_text = self._format_value(row["query_value"])
        if layperson:
            return (
                f" For {row['feature']}, the value {query_text} appears "
                f"in {probability:.1f}% of the learned {fact_text} pattern."
            )
        return (
            f" Categorical evidence: {row['feature']}={query_text} has "
            f"marginal probability {probability / 100.0:.3f} in the "
            f"{fact_text} mixture profile."
        )

    def _behavioral_importance(self, evaluation: pd.DataFrame) -> pd.Series:
        rng = np.random.default_rng(self.random_state)
        probability_mode = hasattr(self.model, "predict_proba")
        if probability_mode:
            baseline = np.asarray(self.model.predict_proba(evaluation), dtype=float)
            if baseline.ndim != 2 or len(baseline) != len(evaluation):
                raise ValueError("model.predict_proba returned an invalid shape.")
        else:
            baseline = np.asarray(self.model.predict(evaluation), dtype=object)
        values: list[float] = []
        for feature in self.feature_names_:
            original = evaluation[feature].to_numpy(copy=True)
            repetitions: list[float] = []
            for _ in range(self.importance_repeats):
                permuted = evaluation.copy()
                permuted[feature] = rng.permutation(original)
                if probability_mode:
                    changed = np.asarray(self.model.predict_proba(permuted), dtype=float)
                    repetitions.append(
                        float(0.5 * np.abs(baseline - changed).sum(axis=1).mean())
                    )
                else:
                    changed = np.asarray(self.model.predict(permuted), dtype=object)
                    repetitions.append(float(np.mean(baseline != changed)))
            values.append(float(np.mean(repetitions)))
        return pd.Series(values, index=self.feature_names_, dtype=float)

    def _ordered_observed_classes(self, predictions: np.ndarray) -> list[Any]:
        observed = list(pd.unique(predictions))
        model_classes = list(getattr(self.model, "classes_", []))
        ordered = [
            value
            for value in model_classes
            if any(self._labels_equal(value, item) for item in observed)
        ]
        ordered.extend(
            value
            for value in observed
            if not any(self._labels_equal(value, item) for item in ordered)
        )
        for value in ordered:
            try:
                hash(value)
            except TypeError as exc:
                raise TypeError("Classifier labels must be hashable scalar values.") from exc
        return ordered

    def _ordered_features(self) -> list[str]:
        positions = {feature: index for index, feature in enumerate(self.feature_names_)}
        return sorted(
            self.feature_names_,
            key=lambda feature: (-float(self.importance_weights_.loc[feature]), positions[feature]),
        )

    def _class_id(self, label: Any, *, role: str) -> int:
        for class_id, known in self.id_to_class_.items():
            if self._labels_equal(label, known):
                return class_id
        raise ValueError(
            f"The {role} class {label!r} was not represented in background predictions."
        )

    def _validate_query(self, query: pd.DataFrame | pd.Series) -> pd.DataFrame:
        if isinstance(query, pd.Series):
            query = query.to_frame().T
        frame = self._validate_frame(
            query, name="query", expected_columns=self.feature_names_
        )
        if len(frame) != 1:
            raise ValueError("query must contain exactly one observation.")
        self.feature_space_.validate(frame)
        return frame

    def _validate_frame(
        self,
        frame: pd.DataFrame,
        *,
        name: str,
        expected_columns: list[str] | None = None,
    ) -> pd.DataFrame:
        if not isinstance(frame, pd.DataFrame):
            raise TypeError(f"{name} must be a pandas DataFrame.")
        if frame.empty:
            raise ValueError(f"{name} must contain at least one observation.")
        if not frame.columns.is_unique:
            raise ValueError(f"{name} columns must be unique.")
        if not all(isinstance(column, str) for column in frame.columns):
            raise TypeError(f"{name} column names must be strings.")
        expected = list(frame.columns) if expected_columns is None else expected_columns
        missing = [feature for feature in expected if feature not in frame.columns]
        extra = [feature for feature in frame.columns if feature not in expected]
        if missing or extra:
            raise ValueError(
                f"{name} columns do not match the fitted features; "
                f"missing={missing}, extra={extra}."
            )
        return frame.loc[:, expected].copy()

    def _require_fitted(self) -> None:
        if not self._is_fitted:
            raise RuntimeError("MixedGMMExplainer must be fitted before explanation.")

    @staticmethod
    def _similarity(distance: float) -> float:
        return float(np.clip(100.0 * (1.0 - distance), 0.0, 100.0))

    @staticmethod
    def _format_value(value: Any) -> str:
        if isinstance(value, (np.integer, int)):
            return str(int(value))
        if isinstance(value, (np.floating, float)):
            numeric = float(value)
            if numeric == 0.0:
                return "0"
            return np.format_float_positional(
                numeric, precision=3, unique=False, fractional=False, trim="-"
            )
        return str(value)

    @staticmethod
    def _labels_equal(left: Any, right: Any) -> bool:
        try:
            return bool(left == right)
        except (TypeError, ValueError):
            return False


__all__ = [
    "MixedContrastiveExplanation",
    "MixedCounterfactualExplanation",
    "MixedGMMExplainer",
    "MixedGlobalExplanation",
    "MixedLocalExplanation",
]
