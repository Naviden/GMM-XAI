"""Unified global and local explanations built from class-conditional GMMs."""

from __future__ import annotations

from dataclasses import dataclass
import logging
import os
from pathlib import Path
import tempfile
import time
from typing import Any

_matplotlib_config = Path(tempfile.gettempdir()) / "gmm_xai_matplotlib"
_matplotlib_config.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_matplotlib_config))

import matplotlib

# Package plots are returned as Figure objects or written to files. A non-GUI
# renderer avoids AppKit crashes when callers such as Streamlit plot from a
# worker thread, while remaining displayable in notebooks and web interfaces.
matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.preprocessing import MinMaxScaler

from .backend import BackendResult, MclustBackend


LOGGER = logging.getLogger(__name__)


def _layperson_audience(audience: str) -> bool:
    """Validate an explanation audience and return whether it is lay-facing."""

    normalized = audience.strip().casefold()
    if normalized not in {"technical", "layperson"}:
        raise ValueError("audience must be either 'Technical' or 'Layperson'.")
    return normalized == "layperson"


@dataclass(frozen=True)
class LocalExplanation:
    """Structured result for one local plain-fact explanation."""

    query: pd.Series
    query_normalized: pd.Series
    predicted_class: Any
    closest_profile_class: Any
    distances: pd.DataFrame
    contributions: pd.DataFrame
    profiles: pd.DataFrame
    neighbor_samples: pd.DataFrame


@dataclass(frozen=True)
class ContrastiveExplanation:
    """Structured answer to why factual class P rather than foil class Q."""

    query: pd.Series
    query_normalized: pd.Series
    fact_class: Any
    foil_class: Any
    fact_profile: pd.Series
    foil_profile: pd.Series
    fact_similarity_percent: float
    foil_similarity_percent: float
    differences: pd.DataFrame


@dataclass(frozen=True)
class CounterfactualExplanation:
    """Nearest valid counterfactual found among GMM-generated candidates."""

    query: pd.Series
    query_normalized: pd.Series
    factual_class: Any
    target_class: Any
    counterfactual: pd.Series
    counterfactual_normalized: pd.Series
    target_probability: float | None
    weighted_distance: float
    changed_features: int
    candidate_count: int
    valid_candidate_count: int
    changes: pd.DataFrame


class GMMExplainer:
    """Explain a fitted tabular classifier using per-prediction GMMs.

    Global explanations summarize the entire sampled class distribution.
    Local plain-fact and contrastive explanations compare queries with global
    class-median profiles. Counterfactual explanations search the generated
    class distributions for nearby domain-valid candidates that attain a
    requested black-box output. The implementation currently supports finite
    numeric pandas DataFrames and classification models exposing ``predict``.
    """

    def __init__(
        self,
        model: Any,
        *,
        backend: MclustBackend | None = None,
        sample_size_per_class: int = 1_000,
        max_components: int = 10,
        fixed_components: int | None = None,
        random_state: int = 42,
        importance_repeats: int = 10,
        importance_mode: str = "behavioral",
        interval: tuple[float, float] = (0.025, 0.975),
        feature_types: dict[str, str] | None = None,
    ) -> None:
        if sample_size_per_class < 10:
            raise ValueError("sample_size_per_class must be at least 10.")
        if max_components < 1:
            raise ValueError("max_components must be at least 1.")
        if fixed_components is not None and fixed_components < 1:
            raise ValueError("fixed_components must be at least 1 when supplied.")
        if importance_repeats < 1:
            raise ValueError("importance_repeats must be at least 1.")
        supported_importance_modes = {
            "behavioral",
            "ground_truth",
            "model_native",
            "uniform",
            "auto",
        }
        if importance_mode not in supported_importance_modes:
            raise ValueError(
                "importance_mode must be one of "
                f"{sorted(supported_importance_modes)}."
            )
        if not (0 <= interval[0] < 0.5 < interval[1] <= 1):
            raise ValueError("interval must straddle 0.5 and remain within [0, 1].")

        self.model = model
        self.backend = backend or MclustBackend()
        self.sample_size_per_class = sample_size_per_class
        self.max_components = max_components
        self.fixed_components = fixed_components
        self.random_state = random_state
        self.importance_repeats = importance_repeats
        self.importance_mode = importance_mode
        self.interval = interval
        self.feature_types = None if feature_types is None else dict(feature_types)
        self._is_fitted = False

    def fit(
        self,
        X_background: pd.DataFrame,
        *,
        X_evaluation: pd.DataFrame | None = None,
        y_evaluation: pd.Series | pd.DataFrame | np.ndarray | None = None,
    ) -> "GMMExplainer":
        """Fit the explanation model around an already-fitted classifier."""

        total_started = time.perf_counter()
        X_background = self._validate_frame(X_background, name="X_background")
        if X_evaluation is None and y_evaluation is not None:
            raise ValueError("y_evaluation cannot be supplied without X_evaluation.")
        if self.importance_mode == "ground_truth" and (
            X_evaluation is None or y_evaluation is None
        ):
            raise ValueError(
                "ground_truth importance requires X_evaluation and y_evaluation."
            )
        if not hasattr(self.model, "predict"):
            raise TypeError("model must expose a predict method.")

        self.feature_names_ = list(X_background.columns)
        self.feature_types_ = self._resolve_feature_types(X_background)
        self.background_ = X_background.copy()

        prediction_started = time.perf_counter()
        predictions = np.asarray(self.model.predict(X_background))
        if predictions.ndim != 1 or len(predictions) != len(X_background):
            raise ValueError("model.predict must return one label per observation.")
        self.prediction_seconds_ = time.perf_counter() - prediction_started

        observed = list(pd.unique(predictions))
        if hasattr(self.model, "classes_"):
            classes = [value for value in self.model.classes_ if value in observed]
            classes.extend(value for value in observed if value not in classes)
        else:
            classes = observed
        if len(classes) < 2:
            raise ValueError(
                "The background data must contain predictions from at least two classes."
            )

        self.classes_ = np.asarray(classes, dtype=object)
        self.class_to_id_ = {label: index for index, label in enumerate(classes)}
        self.id_to_class_ = {index: label for label, index in self.class_to_id_.items()}

        counts = pd.Series(predictions).value_counts()
        sparse = {label: int(counts.get(label, 0)) for label in classes if counts.get(label, 0) < 3}
        if sparse:
            raise ValueError(
                "Each predicted class needs at least three background observations; "
                f"insufficient classes: {sparse}"
            )

        self.scaler_ = MinMaxScaler()
        normalized = pd.DataFrame(
            self.scaler_.fit_transform(X_background),
            columns=self.feature_names_,
            index=X_background.index,
        )

        importance_started = time.perf_counter()
        self.feature_importance_, self.importance_source_ = self._feature_importance(
            X_background,
            X_evaluation=X_evaluation,
            y_evaluation=y_evaluation,
        )
        importance_abs = self.feature_importance_.abs()
        if not np.isfinite(importance_abs.to_numpy()).all() or np.isclose(
            importance_abs.sum(), 0.0
        ):
            importance_abs = pd.Series(
                np.ones(len(self.feature_names_)), index=self.feature_names_, dtype=float
            )
            self.importance_source_ += "; uniform fallback because all magnitudes were zero"
        self.importance_weights_ = importance_abs / importance_abs.sum()
        self.importance_seconds_ = time.perf_counter() - importance_started

        backend_input = normalized.copy()
        backend_input["class_id"] = [self.class_to_id_[label] for label in predictions]
        self.backend_result_: BackendResult = self.backend.fit_sample(
            backend_input,
            sample_size_per_class=self.sample_size_per_class,
            max_components=self.max_components,
            fixed_components=self.fixed_components,
            random_state=self.random_state,
        )

        samples = self.backend_result_.samples.copy()
        self._validate_backend_samples(samples)
        samples["class_id"] = samples["class_id"].astype(int)
        samples["component"] = samples["component"].astype(int)
        self.samples_normalized_ = samples
        self.components_ = self.backend_result_.components.copy()
        self.model_selection_ = self.backend_result_.model_selection.copy()
        self.model_selection_["class_label"] = self.model_selection_["class_id"].map(
            self.id_to_class_
        )

        summary_started = time.perf_counter()
        self.global_summary_ = self._build_global_summary()
        self.summary_seconds_ = time.perf_counter() - summary_started
        self.total_fit_seconds_ = time.perf_counter() - total_started
        self.timings_ = {
            "prediction_seconds": self.prediction_seconds_,
            "importance_seconds": self.importance_seconds_,
            "mclust_backend_seconds": self.backend_result_.elapsed_seconds,
            "summary_seconds": self.summary_seconds_,
            "total_fit_seconds": self.total_fit_seconds_,
        }
        self._is_fitted = True
        LOGGER.info("GMMExplainer fit completed in %.3f seconds", self.total_fit_seconds_)
        return self

    def explain_global(self) -> pd.DataFrame:
        """Return per-class, per-feature global distribution summaries."""

        self._require_fitted()
        return self.global_summary_.copy()

    def explain_global_text(
        self,
        *,
        top_features: int = 3,
        audience: str = "Technical",
    ) -> str:
        """Describe the global plain-fact plot with deterministic templates.

        The returned text is assembled only from the fitted GMM summaries and
        feature-importance ordering. No language model is used.
        """

        self._require_fitted()
        if top_features < 1:
            raise ValueError("top_features must be positive.")

        layperson = _layperson_audience(audience)

        selected = self._feature_order()[: min(top_features, len(self.feature_names_))]
        if layperson:
            paragraphs = [
                "Overall explanation: these are the typical measurement patterns "
                "seen among examples that receive each model result."
            ]
        else:
            paragraphs = [
                "Global plain-fact explanation: the black-box prediction patterns "
                "are summarized by class-conditional GMM profiles."
            ]
        for class_id, class_label in self.id_to_class_.items():
            summary = self.global_summary_[
                self.global_summary_["class_id"] == class_id
            ].set_index("feature")
            details = []
            for feature in selected:
                row = summary.loc[feature]
                if self.feature_types_[feature] == "binary":
                    displayed = int(row["median_normalized"] >= 0.5)
                    if layperson:
                        details.append(f"{feature} is usually shown as {displayed}")
                    else:
                        details.append(
                            f"{feature} has a displayed binary median of {displayed}"
                        )
                else:
                    if layperson:
                        details.append(
                            f"{feature} is typically around "
                            f"{self._format_text_value(row['median'])}, with most "
                            f"generated examples ranging from "
                            f"{self._format_text_value(row['lower'])} to "
                            f"{self._format_text_value(row['upper'])}"
                        )
                    else:
                        details.append(
                            f"{feature} has a median of "
                            f"{self._format_text_value(row['median'])} and a central "
                            f"interval from {self._format_text_value(row['lower'])} "
                            f"to {self._format_text_value(row['upper'])}"
                        )
            if layperson:
                lead = f"For the result {class_label}, the most important measurements are: "
            else:
                lead = f"For class {class_label}, the most influential features are: "
            paragraphs.append(lead + "; ".join(details) + ".")

        if layperson:
            paragraphs.append(
                "This describes patterns in the model's results. It does not mean "
                "that changing one measurement will necessarily change the result."
            )
        else:
            paragraphs.append(
                "This is a distributional explanation of the black-box model's "
                "behavior, not a causal rule."
            )
        return "\n\n".join(paragraphs)

    def explain_local(
        self, query: pd.DataFrame | pd.Series, *, neighbors_per_class: int = 50
    ) -> LocalExplanation:
        """Compare one query with each global GMM class-median profile.

        Nearest generated samples are retained as local context and for the
        mean-neighbor diagnostic, but they do not define the similarity score.
        """

        self._require_fitted()
        if neighbors_per_class < 1:
            raise ValueError("neighbors_per_class must be positive.")
        query_frame = self._validate_query(query)
        query_values = query_frame.iloc[0]
        query_normalized_values = self._project_for_display(
            self.scaler_.transform(query_frame)[0],
            self.feature_names_,
        )
        query_normalized = pd.Series(
            query_normalized_values, index=self.feature_names_, name="query_normalized"
        )
        predicted_class = self.model.predict(query_frame)[0]

        weights = self.importance_weights_.loc[self.feature_names_].to_numpy(dtype=float)
        distance_rows: list[dict[str, Any]] = []
        contribution_rows: list[dict[str, Any]] = []
        profile_rows: list[dict[str, Any]] = []
        neighbor_frames: list[pd.DataFrame] = []

        for class_id, class_label in self.id_to_class_.items():
            class_samples = self.samples_normalized_[
                self.samples_normalized_["class_id"] == class_id
            ].reset_index(drop=True)
            matrix = class_samples[self.feature_names_].to_numpy(dtype=float)
            squared = np.sum(weights * (matrix - query_normalized_values) ** 2, axis=1)
            count = min(neighbors_per_class, len(class_samples))
            nearest_indices = np.argsort(squared, kind="stable")[:count]
            nearest = class_samples.iloc[nearest_indices].copy()
            nearest["neighbor_distance"] = np.sqrt(squared[nearest_indices])
            neighbor_frames.append(nearest)

            profile = self._global_median_profile(
                class_id,
                self.feature_names_,
            )
            delta = query_normalized - profile
            weighted_squared = self.importance_weights_ * delta.pow(2)
            profile_distance = float(np.sqrt(weighted_squared.sum()))
            mean_neighbor_distance = float(nearest["neighbor_distance"].mean())
            total_squared = float(weighted_squared.sum())

            distance_rows.append(
                {
                    "class_id": class_id,
                    "class_label": class_label,
                    "profile_distance": profile_distance,
                    "mean_neighbor_distance": mean_neighbor_distance,
                    "neighbors": count,
                }
            )
            profile_rows.append(
                {"class_id": class_id, "class_label": class_label, **profile.to_dict()}
            )
            for feature in self.feature_names_:
                contribution = float(weighted_squared.loc[feature])
                contribution_rows.append(
                    {
                        "class_id": class_id,
                        "class_label": class_label,
                        "feature": feature,
                        "query_normalized": float(query_normalized.loc[feature]),
                        "profile_normalized": float(profile.loc[feature]),
                        "difference": float(delta.loc[feature]),
                        "importance_weight": float(
                            self.importance_weights_.loc[feature]
                        ),
                        "weighted_squared_difference": contribution,
                        "share_of_squared_distance": (
                            contribution / total_squared if total_squared > 0 else 0.0
                        ),
                    }
                )

        distances = pd.DataFrame(distance_rows).sort_values(
            ["profile_distance", "mean_neighbor_distance"], ignore_index=True
        )
        distances["similarity_percent"] = distances["profile_distance"].map(
            self._profile_similarity_percent
        )
        closest_profile_class = distances.at[0, "class_label"]
        contributions = pd.DataFrame(contribution_rows)
        profiles = pd.DataFrame(profile_rows)
        neighbor_samples = pd.concat(neighbor_frames, ignore_index=True)

        return LocalExplanation(
            query=query_values.copy(),
            query_normalized=query_normalized,
            predicted_class=predicted_class,
            closest_profile_class=closest_profile_class,
            distances=distances,
            contributions=contributions,
            profiles=profiles,
            neighbor_samples=neighbor_samples,
        )

    def explain_local_text(
        self,
        explanation: LocalExplanation,
        *,
        instance_label: str | int | None = None,
        top_features: int = 3,
        audience: str = "Technical",
    ) -> str:
        """Describe a local plain-fact explanation using fixed templates.

        Similarity is the complement of weighted Euclidean profile distance on
        the normalized feature scale. It is deliberately reported as a score,
        not as a model probability or calibrated confidence.
        """

        self._require_fitted()
        if top_features < 1:
            raise ValueError("top_features must be positive.")

        layperson = _layperson_audience(audience)

        label = explanation.query.name if instance_label is None else instance_label
        subject = "This instance" if label is None else f"Instance {label}"
        predicted = explanation.predicted_class
        distances = explanation.distances.copy()
        if "similarity_percent" not in distances:
            distances["similarity_percent"] = distances["profile_distance"].map(
                self._profile_similarity_percent
            )

        predicted_rows = distances[distances["class_label"] == predicted]
        if predicted_rows.empty:
            if layperson:
                return (
                    f"{subject} receives the model result {predicted}, but no "
                    "typical comparison pattern is available for that result."
                )
            return (
                f"{subject} is classified by the black-box model as {predicted}, "
                "but no fitted GMM profile is available for that output."
            )

        fact = predicted_rows.iloc[0]
        alternatives = distances[distances["class_label"] != predicted].sort_values(
            "similarity_percent", ascending=False, kind="stable"
        )
        fact_similarity = float(fact["similarity_percent"])

        if alternatives.empty:
            if layperson:
                comparison = (
                    f"It matches the typical pattern for {predicted} by "
                    f"{fact_similarity:.1f}%."
                )
            else:
                comparison = (
                    f"Its similarity score to the global {predicted} GMM profile is "
                    f"{fact_similarity:.1f}%."
                )
        else:
            foil = alternatives.iloc[0]
            foil_class = foil["class_label"]
            foil_similarity = float(foil["similarity_percent"])
            gap = fact_similarity - foil_similarity
            if gap >= 15:
                qualifier = "much more similar"
            elif gap >= 5:
                qualifier = "more similar"
            elif gap >= 0:
                qualifier = "slightly more similar"
            else:
                qualifier = "less similar"
            if layperson and gap >= 0:
                comparison = (
                    f"Its measurements match the typical pattern for {predicted} "
                    f"by {fact_similarity:.1f}%, compared with "
                    f"{foil_similarity:.1f}% for the next closest result, "
                    f"{foil_class}."
                )
            elif layperson:
                case_kind = "close-call" if abs(gap) < 5.0 else "unusual"
                comparison = (
                    f"This is a {case_kind} case. Its measurements match the "
                    f"typical pattern for {predicted} by {fact_similarity:.1f}% "
                    f"and the pattern for {foil_class} by {foil_similarity:.1f}%. "
                    "These pattern matches do not decide the model's result; the "
                    "model uses its own calculation."
                )
            elif gap >= 0:
                comparison = (
                    f"This plain-fact explanation is supported because its feature "
                    f"profile is {qualifier} to the global GMM profile for "
                    f"{predicted} ({fact_similarity:.1f}%) than to the next closest "
                    f"class, {foil_class} ({foil_similarity:.1f}%)."
                )
            else:
                case_kind = (
                    "a boundary" if abs(gap) < 5.0 else "an atypical"
                )
                comparison = (
                    f"The GMM layer identifies this as {case_kind} profile: its "
                    f"similarity is {fact_similarity:.1f}% to the global GMM profile "
                    f"for {predicted} and {foil_similarity:.1f}% to "
                    f"{foil_class}. This does not imply that the output should be "
                    f"{foil_class}; global medians summarize prediction patterns, "
                    "whereas the black box applies its own decision function."
                )

        fact_contributions = explanation.contributions[
            explanation.contributions["class_label"] == predicted
        ].copy()
        fact_contributions["weighted_match"] = fact_contributions[
            "importance_weight"
        ] * (
            1.0
            - fact_contributions["difference"].abs().clip(lower=0.0, upper=1.0)
        )
        strongest = fact_contributions.sort_values(
            "weighted_match", ascending=False, kind="stable"
        ).head(min(top_features, len(fact_contributions)))
        feature_text = ", ".join(str(value) for value in strongest["feature"])

        if layperson:
            opening = f"{subject} receives the model result {predicted}."
            return (
                f"{opening} {comparison} The measurements that best match the "
                f"usual {predicted} pattern are {feature_text}. The match "
                "percentages describe resemblance; they are not the model's "
                "confidence in its answer."
            )

        opening = f"{subject} is classified by the black-box model as {predicted}."
        return (
            f"{opening} {comparison} The strongest high-importance profile "
            f"matches are {feature_text}. Similarity percentages are deterministic "
            "GMM-XAI profile scores, not prediction probabilities."
        )

    def explain_contrastive(
        self,
        query: pd.DataFrame | pd.Series,
        *,
        foil_class: Any | None = None,
    ) -> ContrastiveExplanation:
        """Explain why the black box returned fact P rather than foil Q."""

        self._require_fitted()
        query_frame = self._validate_query(query)
        query_values = query_frame.iloc[0].copy()
        query_normalized_values = self._project_for_display(
            self.scaler_.transform(query_frame)[0],
            self.feature_names_,
        )
        query_normalized = pd.Series(
            query_normalized_values,
            index=self.feature_names_,
            name="query_normalized",
        )
        fact_class = self.model.predict(query_frame)[0]
        fact_id = self._class_id_for_explanation(fact_class, role="fact")
        fact_profile = self._global_median_profile(
            fact_id,
            self.feature_names_,
        )
        foil_class = self._resolve_contrastive_foil(
            fact_class,
            query_normalized,
            foil_class,
        )
        foil_id = self._class_id_for_explanation(foil_class, role="foil")
        foil_profile = self._global_median_profile(
            foil_id,
            self.feature_names_,
        )

        weights = self.importance_weights_.loc[self.feature_names_]
        fact_delta = query_normalized - fact_profile
        foil_delta = query_normalized - foil_profile
        fact_squared = weights * fact_delta.pow(2)
        foil_squared = weights * foil_delta.pow(2)
        fact_distance = float(np.sqrt(fact_squared.sum()))
        foil_distance = float(np.sqrt(foil_squared.sum()))

        profile_values = np.vstack(
            [fact_profile.to_numpy(dtype=float), foil_profile.to_numpy(dtype=float)]
        )
        raw_profiles = self.scaler_.inverse_transform(profile_values)
        rows: list[dict[str, Any]] = []
        for feature_index, feature in enumerate(self.feature_names_):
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
                    "query_value": float(query_values.loc[feature]),
                    "fact_median": float(raw_profiles[0, feature_index]),
                    "foil_median": float(raw_profiles[1, feature_index]),
                    "query_normalized": float(query_normalized.loc[feature]),
                    "fact_median_normalized": float(fact_profile.loc[feature]),
                    "foil_median_normalized": float(foil_profile.loc[feature]),
                    "importance_weight": float(weights.loc[feature]),
                    "fact_weighted_squared_distance": float(
                        fact_squared.loc[feature]
                    ),
                    "foil_weighted_squared_distance": float(
                        foil_squared.loc[feature]
                    ),
                    "contrastive_advantage": advantage,
                    "absolute_advantage": abs(advantage),
                    "effect": effect,
                }
            )
        differences = pd.DataFrame(rows).sort_values(
            "absolute_advantage",
            ascending=False,
            kind="stable",
            ignore_index=True,
        )

        return ContrastiveExplanation(
            query=query_values,
            query_normalized=query_normalized,
            fact_class=fact_class,
            foil_class=foil_class,
            fact_profile=fact_profile,
            foil_profile=foil_profile,
            fact_similarity_percent=self._profile_similarity_percent(fact_distance),
            foil_similarity_percent=self._profile_similarity_percent(foil_distance),
            differences=differences,
        )

    def explain_contrastive_text(
        self,
        explanation: ContrastiveExplanation,
        *,
        instance_label: str | int | None = None,
        top_features: int = 3,
        audience: str = "Technical",
    ) -> str:
        """Describe a P-rather-than-Q comparison with fixed templates."""

        self._require_fitted()
        if top_features < 1:
            raise ValueError("top_features must be positive.")
        layperson = _layperson_audience(audience)
        subject = (
            "This instance"
            if instance_label is None
            else f"Instance {instance_label}"
        )
        fact = explanation.fact_class
        foil = explanation.foil_class
        gap = (
            explanation.fact_similarity_percent
            - explanation.foil_similarity_percent
        )
        if layperson and gap >= 0:
            assessment = (
                f"Its measurements match the usual {fact} pattern by "
                f"{explanation.fact_similarity_percent:.1f}% and the usual "
                f"{foil} pattern by {explanation.foil_similarity_percent:.1f}%. "
                f"This comparison supports {fact} over {foil}."
            )
        elif layperson:
            assessment = (
                f"Its measurements match the usual {fact} pattern by "
                f"{explanation.fact_similarity_percent:.1f}% and the usual "
                f"{foil} pattern by {explanation.foil_similarity_percent:.1f}%. "
                "The pattern comparison alone therefore does not confirm the "
                "model's choice."
            )
        elif gap >= 0:
            assessment = (
                f"Its global-profile similarity is "
                f"{explanation.fact_similarity_percent:.1f}% for {fact} and "
                f"{explanation.foil_similarity_percent:.1f}% for {foil}, so the "
                "GMM profile comparison supports the observed contrast."
            )
        else:
            assessment = (
                f"Its global-profile similarity is "
                f"{explanation.fact_similarity_percent:.1f}% for {fact} and "
                f"{explanation.foil_similarity_percent:.1f}% for {foil}; therefore, "
                "the global median profiles do not support the black-box contrast "
                "on similarity alone."
            )

        supportive = explanation.differences[
            explanation.differences["contrastive_advantage"] > 0
        ].head(top_features)
        if supportive.empty:
            if layperson:
                evidence = (
                    f"No single measurement is a stronger match for {fact} than "
                    f"for {foil}."
                )
            else:
                evidence = (
                    "No individual feature is closer, after weighting, to the fact "
                    "profile than to the foil profile."
                )
        else:
            details = []
            for row in supportive.itertuples(index=False):
                if layperson:
                    details.append(
                        f"{row.feature} is {self._format_text_value(row.query_value)} "
                        f"(usual {fact} value "
                        f"{self._format_text_value(row.fact_median)}; usual {foil} "
                        f"value {self._format_text_value(row.foil_median)})"
                    )
                else:
                    details.append(
                        f"{row.feature}={self._format_text_value(row.query_value)} "
                        f"({fact} median {self._format_text_value(row.fact_median)}; "
                        f"{foil} median {self._format_text_value(row.foil_median)})"
                    )
            if layperson:
                evidence = "The measurements that most favor this result are "
            else:
                evidence = "The strongest distinguishing features are "
            evidence += "; ".join(details) + "."

        if layperson:
            return (
                f"Why {fact} instead of {foil}? {subject} received {fact}. "
                f"{assessment} {evidence} This comparison describes patterns in "
                "the model's results. It does not prove that changing a "
                "measurement would cause a different result."
            )

        return (
            f"{subject} was classified by the black-box model as {fact} rather "
            f"than {foil}. {assessment} {evidence} This is an associative "
            "contrast between model-derived profiles, not a causal explanation."
        )

    def explain_counterfactual(
        self,
        query: pd.DataFrame | pd.Series,
        *,
        target_class: Any | None = None,
    ) -> CounterfactualExplanation:
        """Find the nearest valid GMM-guided counterfactual candidate.

        Candidates come from alternative class-conditional mixtures, are
        projected to observed numeric domains, and must attain their target
        output when evaluated by the black box. The search is finite and does
        not claim a globally minimal or causal intervention.
        """

        self._require_fitted()
        query_frame = self._validate_query(query)
        query_values = query_frame.iloc[0].copy()
        query_normalized_values = self._project_for_display(
            self.scaler_.transform(query_frame)[0],
            self.feature_names_,
        )
        query_normalized = pd.Series(
            query_normalized_values,
            index=self.feature_names_,
            name="query_normalized",
        )
        factual_class = self.model.predict(query_frame)[0]
        self._class_id_for_explanation(factual_class, role="factual")

        if target_class is None:
            target_classes = [
                class_label
                for class_label in self.classes_
                if class_label != factual_class
            ]
        else:
            self._validate_foil_class(factual_class, target_class)
            target_classes = [target_class]

        weights = self.importance_weights_.loc[self.feature_names_].to_numpy(
            dtype=float
        )
        best: tuple[float, Any, pd.Series, pd.Series] | None = None
        candidate_count = 0
        valid_candidate_count = 0

        for candidate_class in target_classes:
            class_id = self._class_id_for_explanation(
                candidate_class,
                role="target",
            )
            samples = self.samples_normalized_[
                self.samples_normalized_["class_id"] == class_id
            ][self.feature_names_].to_numpy(dtype=float)
            candidate_count += len(samples)
            raw_candidates, normalized_candidates = self._project_candidates_to_domain(
                samples
            )
            predictions = np.asarray(self.model.predict(raw_candidates))
            valid_mask = predictions == candidate_class
            valid_candidate_count += int(valid_mask.sum())
            if not valid_mask.any():
                continue

            valid_raw = raw_candidates.loc[valid_mask].reset_index(drop=True)
            valid_normalized = normalized_candidates.loc[valid_mask].reset_index(
                drop=True
            )
            deltas = valid_normalized.to_numpy(dtype=float) - query_normalized_values
            distances = np.sqrt(np.sum(weights * deltas**2, axis=1))
            nearest_index = int(np.argmin(distances))
            candidate = (
                float(distances[nearest_index]),
                candidate_class,
                valid_raw.iloc[nearest_index].copy(),
                valid_normalized.iloc[nearest_index].copy(),
            )
            if best is None or candidate[0] < best[0]:
                best = candidate

        if best is None:
            target_text = (
                "any alternative class"
                if target_class is None
                else repr(target_class)
            )
            raise RuntimeError(
                "No GMM-generated candidate attained the requested black-box "
                f"output {target_text}. Increase the GMM sample size or choose "
                "another query or foil."
            )

        distance, selected_target, counterfactual, counterfactual_normalized = best
        predicted_target = self.model.predict(counterfactual.to_frame().T)[0]
        if predicted_target != selected_target:  # pragma: no cover - defensive
            raise RuntimeError("The selected counterfactual failed its target check.")

        target_probability: float | None = None
        if hasattr(self.model, "predict_proba") and hasattr(self.model, "classes_"):
            class_position = list(self.model.classes_).index(selected_target)
            target_probability = float(
                self.model.predict_proba(counterfactual.to_frame().T)[
                    0, class_position
                ]
            )

        raw_delta = counterfactual - query_values
        normalized_delta = counterfactual_normalized - query_normalized
        changed = ~np.isclose(raw_delta.to_numpy(dtype=float), 0.0, atol=1e-9)
        change_rows: list[dict[str, Any]] = []
        for feature_index, feature in enumerate(self.feature_names_):
            delta = float(raw_delta.loc[feature])
            if delta > 0:
                direction = "increase"
            elif delta < 0:
                direction = "decrease"
            else:
                direction = "unchanged"
            normalized_change = float(abs(normalized_delta.loc[feature]))
            squared_change = float(
                self.importance_weights_.loc[feature]
                * normalized_delta.loc[feature] ** 2
            )
            change_rows.append(
                {
                    "feature": feature,
                    "feature_type": self.feature_types_[feature],
                    "factual_value": float(query_values.loc[feature]),
                    "counterfactual_value": float(counterfactual.loc[feature]),
                    "change": delta,
                    "direction": direction,
                    "changed": bool(changed[feature_index]),
                    "absolute_normalized_change": normalized_change,
                    "importance_weight": float(
                        self.importance_weights_.loc[feature]
                    ),
                    "weighted_squared_change": squared_change,
                }
            )
        changes = pd.DataFrame(change_rows).sort_values(
            ["changed", "weighted_squared_change"],
            ascending=[False, False],
            kind="stable",
            ignore_index=True,
        )

        return CounterfactualExplanation(
            query=query_values,
            query_normalized=query_normalized,
            factual_class=factual_class,
            target_class=selected_target,
            counterfactual=counterfactual,
            counterfactual_normalized=counterfactual_normalized,
            target_probability=target_probability,
            weighted_distance=distance,
            changed_features=int(changed.sum()),
            candidate_count=candidate_count,
            valid_candidate_count=valid_candidate_count,
            changes=changes,
        )

    def explain_counterfactual_text(
        self,
        explanation: CounterfactualExplanation,
        *,
        instance_label: str | int | None = None,
        top_changes: int = 4,
        audience: str = "Technical",
    ) -> str:
        """Describe a valid finite-search counterfactual with fixed templates."""

        self._require_fitted()
        if top_changes < 1:
            raise ValueError("top_changes must be positive.")
        layperson = _layperson_audience(audience)
        subject = (
            "This instance"
            if instance_label is None
            else f"Instance {instance_label}"
        )
        changed = explanation.changes[explanation.changes["changed"]].head(
            top_changes
        )
        details = [
            f"{row.feature} from {self._format_text_value(row.factual_value)} "
            f"to {self._format_text_value(row.counterfactual_value)}"
            for row in changed.itertuples(index=False)
        ]
        changes_text = "; ".join(details)
        if explanation.changed_features > len(changed):
            change_lead = "The most important changes are"
        else:
            change_lead = "The changes are"
        probability_text = ""
        if explanation.target_probability is not None:
            if layperson:
                probability_text = (
                    f" The model gives {explanation.target_class} "
                    f"{100.0 * explanation.target_probability:.1f}% support after "
                    "these changes."
                )
            else:
                probability_text = (
                    f" The black-box probability for {explanation.target_class} at "
                    f"the counterfactual is "
                    f"{100.0 * explanation.target_probability:.1f}%."
                )
        if layperson:
            return (
                f"{subject} currently receives the model result "
                f"{explanation.factual_class}. The closest alternative found "
                f"receives {explanation.target_class} and changes "
                f"{explanation.changed_features} measurements. {change_lead} "
                f"{changes_text}.{probability_text} The search checked "
                f"{explanation.candidate_count} generated examples and found "
                f"{explanation.valid_candidate_count} that produced the requested "
                "result. This is one nearby example, not advice or proof that the "
                "changes are possible in real life."
            )
        return (
            f"{subject} is classified by the black-box model as "
            f"{explanation.factual_class}. The nearest valid GMM-guided "
            f"counterfactual found is classified as {explanation.target_class} "
            f"and changes {explanation.changed_features} features. {change_lead} "
            f"{changes_text}."
            f"{probability_text} It has an importance-weighted normalized distance "
            f"of {explanation.weighted_distance:.3f} and was selected from "
            f"{explanation.valid_candidate_count} valid candidates among "
            f"{explanation.candidate_count} generated candidates. This is a "
            "valid black-box counterfactual found by finite search, not a causal "
            "or actionable recommendation."
        )

    def plot_global(
        self,
        output_path: str | Path | None = None,
        *,
        max_sample_lines_per_class: int = 1_000,
        audience: str = "Technical",
    ) -> tuple[plt.Figure, plt.Axes]:
        """Draw global class distributions and medians as parallel profiles."""

        self._require_fitted()
        layperson = _layperson_audience(audience)
        order = self._feature_order()
        y = self._profile_positions(order)
        figure, axis = self._parallel_canvas(
            order,
            title=(
                "Typical Patterns by Model Result"
                if layperson
                else "Global GMM Class Profiles"
            ),
        )

        colors = self._class_colors()
        for class_id, class_label in self.id_to_class_.items():
            class_samples = self.samples_normalized_[
                self.samples_normalized_["class_id"] == class_id
            ]
            display = self._sample_for_plot(
                class_samples, max_sample_lines_per_class, self.random_state + class_id
            )
            display_values = self._project_for_display(
                display[order].to_numpy(dtype=float), order
            )
            for row in display_values:
                axis.plot(row, y, color=colors[class_id], alpha=0.025, linewidth=0.7)

            medians = self._global_median_profile(class_id, order).to_numpy(
                dtype=float
            )
            axis.plot(
                medians,
                y,
                color="black",
                marker="o",
                markerfacecolor=colors[class_id],
                markersize=9,
                markeredgecolor="black",
                linewidth=1.8,
                label=(
                    f"Typical {class_label}"
                    if layperson
                    else f"{class_label} Class Median"
                ),
                zorder=10,
            )

        axis.legend(loc="lower center", ncol=min(len(self.classes_), 4))
        self._save_figure(figure, output_path)
        return figure, axis

    def plot_local(
        self,
        explanation: LocalExplanation,
        output_path: str | Path | None = None,
        *,
        max_sample_lines_per_class: int = 1_000,
        audience: str = "Technical",
    ) -> tuple[plt.Figure, plt.Axes]:
        """Draw a query over the sampled class distributions and medians.

        The complete class distributions provide the same visual context as the
        original Rice experiment. The solid profiles are the same global class
        medians used by the machine-readable similarity calculation.
        """

        self._require_fitted()
        layperson = _layperson_audience(audience)
        order = self._feature_order()
        y = self._profile_positions(order)
        figure, axis = self._parallel_canvas(
            order,
            title=(
                "How This Case Compares with Typical Patterns"
                if layperson
                else "Line Plot of Points"
            ),
        )

        colors = self._class_colors()
        for class_id, class_label in self.id_to_class_.items():
            class_samples = self.samples_normalized_[
                self.samples_normalized_["class_id"] == class_id
            ]
            display = self._sample_for_plot(
                class_samples,
                max_sample_lines_per_class,
                self.random_state + class_id,
            )
            display_values = self._project_for_display(
                display[order].to_numpy(dtype=float), order
            )
            for row in display_values:
                axis.plot(row, y, color=colors[class_id], alpha=0.025, linewidth=0.7)

            profile = self._global_median_profile(class_id, order).to_numpy(
                dtype=float
            )
            axis.plot(
                profile,
                y,
                color="black",
                marker="o",
                markerfacecolor=colors[class_id],
                markersize=9,
                markeredgecolor="black",
                linewidth=1.8,
                label=(
                    f"Typical {class_label}"
                    if layperson
                    else f"{class_label} Class Median"
                ),
                zorder=10,
            )

        query = explanation.query_normalized.loc[order].to_numpy(dtype=float)
        query = self._project_for_display(query, order)
        axis.plot(
            query,
            y,
            color="#ffff00",
            marker="o",
            markersize=10,
            markeredgecolor="black",
            linewidth=2.0,
            label="This case" if layperson else "Query",
            zorder=11,
        )
        x_min = min(-0.8, float(np.nanmin(query)) - 0.05)
        x_max = max(1.2, float(np.nanmax(query)) + 0.05)
        axis.set_xlim(x_min, x_max)
        axis.legend(loc="lower center", ncol=min(len(self.classes_) + 1, 4))
        self._save_figure(figure, output_path)
        return figure, axis

    def plot_contrastive(
        self,
        explanation: ContrastiveExplanation,
        output_path: str | Path | None = None,
        *,
        max_sample_lines_per_class: int = 1_000,
        audience: str = "Technical",
    ) -> tuple[plt.Figure, plt.Axes]:
        """Plot fact P and foil Q profiles with the observed query."""

        layperson = _layperson_audience(audience)
        figure, axis, order, y = self._plot_selected_class_profiles(
            [explanation.fact_class, explanation.foil_class],
            title=(
                f"Why {explanation.fact_class} rather than "
                f"{explanation.foil_class}?"
            ),
            max_sample_lines_per_class=max_sample_lines_per_class,
            audience=audience,
        )
        query = self._project_for_display(
            explanation.query_normalized.loc[order].to_numpy(dtype=float),
            order,
        )
        axis.plot(
            query,
            y,
            color="#ffff00",
            marker="o",
            markersize=10,
            markeredgecolor="black",
            linewidth=2.0,
            label="This case" if layperson else "Query",
            zorder=11,
        )
        axis.legend(loc="lower center", ncol=3)
        self._save_figure(figure, output_path)
        return figure, axis

    def plot_counterfactual(
        self,
        explanation: CounterfactualExplanation,
        output_path: str | Path | None = None,
        *,
        max_sample_lines_per_class: int = 1_000,
        audience: str = "Technical",
    ) -> tuple[plt.Figure, plt.Axes]:
        """Plot factual and counterfactual profiles in their GMM context."""

        layperson = _layperson_audience(audience)
        figure, axis, order, y = self._plot_selected_class_profiles(
            [explanation.factual_class, explanation.target_class],
            title=(
                f"Nearby Alternative: {explanation.factual_class} to "
                f"{explanation.target_class}"
                if layperson
                else f"Counterfactual: {explanation.factual_class} to "
                f"{explanation.target_class}"
            ),
            max_sample_lines_per_class=max_sample_lines_per_class,
            audience=audience,
        )
        factual = self._project_for_display(
            explanation.query_normalized.loc[order].to_numpy(dtype=float),
            order,
        )
        counterfactual = self._project_for_display(
            explanation.counterfactual_normalized.loc[order].to_numpy(dtype=float),
            order,
        )
        axis.plot(
            factual,
            y,
            color="#ffff00",
            marker="o",
            markersize=10,
            markeredgecolor="black",
            linewidth=2.0,
            label="Current case" if layperson else "Factual query",
            zorder=11,
        )
        axis.plot(
            counterfactual,
            y,
            color="#00b56a",
            marker="D",
            markersize=9,
            markeredgecolor="black",
            linewidth=2.2,
            label="Nearby alternative" if layperson else "Counterfactual",
            zorder=12,
        )
        axis.legend(loc="lower center", ncol=4)
        self._save_figure(figure, output_path)
        return figure, axis

    def _feature_importance(
        self,
        X_background: pd.DataFrame,
        *,
        X_evaluation: pd.DataFrame | None,
        y_evaluation: pd.Series | pd.DataFrame | np.ndarray | None,
    ) -> tuple[pd.Series, str]:
        if self.importance_mode == "uniform":
            return (
                pd.Series(
                    np.ones(len(self.feature_names_), dtype=float),
                    index=self.feature_names_,
                ),
                "uniform weighting",
            )

        if self.importance_mode == "behavioral":
            evaluation = X_background if X_evaluation is None else X_evaluation
            return self._behavioral_permutation_importance(evaluation)

        if self.importance_mode == "ground_truth":
            if X_evaluation is None or y_evaluation is None:
                raise ValueError(
                    "ground_truth importance requires X_evaluation and y_evaluation."
                )
            return self._ground_truth_permutation_importance(
                X_evaluation,
                y_evaluation,
                source="held-out ground-truth permutation importance",
            )

        if self.importance_mode == "model_native":
            native = self._model_native_importance()
            if native is None:
                raise ValueError(
                    "model_native importance is unavailable for this classifier."
                )
            return native, "model-native absolute feature importance"

        # ``auto`` preserves the original fallback order for explicit legacy
        # experiments. It is intentionally not the default: performance
        # against ground truth and the black box's own behavior are different
        # explanation targets.
        if X_evaluation is not None and y_evaluation is not None:
            return self._ground_truth_permutation_importance(
                X_evaluation,
                y_evaluation,
                source="held-out permutation importance (legacy auto mode)",
            )
        native = self._model_native_importance()
        if native is not None:
            return native, "model-native absolute feature importance"
        return (
            pd.Series(
                np.ones(len(self.feature_names_), dtype=float),
                index=self.feature_names_,
            ),
            "uniform fallback; no evaluation data or model-native importance",
        )

    def _ground_truth_permutation_importance(
        self,
        X_evaluation: pd.DataFrame,
        y_evaluation: pd.Series | pd.DataFrame | np.ndarray,
        *,
        source: str,
    ) -> tuple[pd.Series, str]:
        evaluation = self._validate_frame(
            X_evaluation,
            name="X_evaluation",
            expected_columns=self.feature_names_,
        )
        y_array = np.asarray(y_evaluation)
        if y_array.ndim == 2 and y_array.shape[1] == 1:
            y_array = y_array.ravel()
        result = permutation_importance(
            self.model,
            evaluation,
            y_array,
            n_repeats=self.importance_repeats,
            random_state=self.random_state,
            n_jobs=1,
        )
        return (
            pd.Series(result.importances_mean, index=self.feature_names_, dtype=float),
            source,
        )

    def _behavioral_permutation_importance(
        self,
        X_evaluation: pd.DataFrame,
    ) -> tuple[pd.Series, str]:
        """Return label-free black-box probability-change importance."""

        evaluation = self._validate_frame(
            X_evaluation,
            name="X_evaluation",
            expected_columns=self.feature_names_,
        )
        rng = np.random.default_rng(self.random_state)
        probability_mode = hasattr(self.model, "predict_proba")
        if probability_mode:
            baseline = np.asarray(self.model.predict_proba(evaluation), dtype=float)
            if baseline.ndim != 2 or len(baseline) != len(evaluation):
                raise ValueError("model.predict_proba returned an invalid shape.")
        else:
            baseline = np.asarray(self.model.predict(evaluation))

        scores = np.zeros(len(self.feature_names_), dtype=float)
        for feature_index, feature in enumerate(self.feature_names_):
            original = evaluation[feature].to_numpy(copy=True)
            repeated_scores: list[float] = []
            for _ in range(self.importance_repeats):
                permuted = evaluation.copy()
                permuted[feature] = rng.permutation(original)
                if probability_mode:
                    changed = np.asarray(
                        self.model.predict_proba(permuted),
                        dtype=float,
                    )
                    repeated_scores.append(
                        float(0.5 * np.abs(baseline - changed).sum(axis=1).mean())
                    )
                else:
                    changed = np.asarray(self.model.predict(permuted))
                    repeated_scores.append(float(np.mean(baseline != changed)))
            scores[feature_index] = float(np.mean(repeated_scores))

        return (
            pd.Series(scores, index=self.feature_names_, dtype=float),
            "label-free behavioral permutation importance",
        )

    def _model_native_importance(self) -> pd.Series | None:
        estimator = self.model
        if hasattr(estimator, "steps") and estimator.steps:
            estimator = estimator.steps[-1][1]

        values = getattr(estimator, "feature_importances_", None)
        if values is not None and len(values) == len(self.feature_names_):
            return pd.Series(values, index=self.feature_names_, dtype=float)

        coefficients = getattr(estimator, "coef_", None)
        if coefficients is not None:
            matrix = np.asarray(coefficients, dtype=float)
            if matrix.ndim == 1:
                matrix = matrix.reshape(1, -1)
            if matrix.shape[1] == len(self.feature_names_):
                return pd.Series(
                    np.mean(np.abs(matrix), axis=0),
                    index=self.feature_names_,
                    dtype=float,
                )
        return None

    def _build_global_summary(self) -> pd.DataFrame:
        lower_q, upper_q = self.interval
        rows: list[dict[str, Any]] = []
        minimum = pd.Series(self.scaler_.data_min_, index=self.feature_names_)
        data_range = pd.Series(self.scaler_.data_range_, index=self.feature_names_)

        for class_id, class_label in self.id_to_class_.items():
            class_samples = self.samples_normalized_[
                self.samples_normalized_["class_id"] == class_id
            ]
            for feature in self.feature_names_:
                values = class_samples[feature].to_numpy(dtype=float)
                raw_lower, median, raw_upper = np.quantile(
                    values, [lower_q, 0.5, upper_q]
                )
                lower = float(np.clip(raw_lower, 0.0, 1.0))
                middle = float(np.clip(median, 0.0, 1.0))
                upper = float(np.clip(raw_upper, 0.0, 1.0))

                rows.append(
                    {
                        "class_id": class_id,
                        "class_label": class_label,
                        "feature": feature,
                        "importance": float(self.feature_importance_.loc[feature]),
                        "importance_weight": float(
                            self.importance_weights_.loc[feature]
                        ),
                        "lower_normalized": lower,
                        "median_normalized": middle,
                        "upper_normalized": upper,
                        "unclipped_lower_normalized": float(raw_lower),
                        "unclipped_upper_normalized": float(raw_upper),
                        "lower": float(minimum[feature] + lower * data_range[feature]),
                        "median": float(minimum[feature] + middle * data_range[feature]),
                        "upper": float(minimum[feature] + upper * data_range[feature]),
                    }
                )
        return pd.DataFrame(rows)

    def _parallel_canvas(
        self, order: list[str], *, title: str
    ) -> tuple[plt.Figure, plt.Axes]:
        # This canvas deliberately follows the visual grammar of the original
        # Rice experiment: wide label margin, half-height grey bands, original
        # min/max values, and no conventional axes or ticks.
        height = max(5.0, 0.60 * len(order) + 0.8)
        figure, axis = plt.subplots(figsize=(12, height))
        band_positions = np.arange(len(order), dtype=float)
        y = self._profile_positions(order)
        for position in band_positions:
            axis.add_patch(
                Rectangle(
                    (0, position),
                    1,
                    0.5,
                    facecolor="black",
                    edgecolor="none",
                    alpha=0.10,
                    zorder=0,
                )
            )

        axis.set_xlim(-0.8, 1.2)
        axis.set_ylim(-0.5, len(order) + 0.5)
        axis.set_yticks([])
        axis.set_xticks([])
        axis.set_title(title)

        minimum = pd.Series(self.scaler_.data_min_, index=self.feature_names_)
        maximum = pd.Series(self.scaler_.data_max_, index=self.feature_names_)
        for position, feature in zip(y, order):
            axis.text(
                -0.70,
                position,
                feature,
                va="center",
                ha="left",
                fontsize=9,
                fontweight="bold",
            )
            axis.text(
                -0.12,
                position,
                self._format_value(minimum[feature]),
                va="center",
                ha="right",
                fontsize=9,
            )
            axis.text(
                1.04,
                position,
                self._format_value(maximum[feature]),
                va="center",
                ha="left",
                fontsize=9,
            )
        header_y = len(order) + 0.02
        axis.text(-0.12, header_y, "Min", ha="right", va="bottom", fontweight="bold")
        axis.text(1.04, header_y, "Max", ha="left", va="bottom", fontweight="bold")
        axis.grid(False)
        figure.subplots_adjust(left=0.01, right=0.99, top=0.93, bottom=0.02)
        return figure, axis

    def _feature_order(self) -> list[str]:
        return list(
            self.feature_importance_.sort_values(
                ascending=False, kind="stable"
            ).index
        )

    @staticmethod
    def _profile_positions(order: list[str]) -> np.ndarray:
        """Return top-to-bottom positions for importance-ordered features."""

        return np.arange(len(order) - 1, -1, -1, dtype=float) + 0.25

    def _class_colors(self) -> dict[int, Any]:
        # Red/blue are retained for the two-class reference experiment. Extra
        # classes receive distinct colors without changing those first entries.
        palette = ("#ff0000", "#0000ff", "#2ca02c", "#ff7f0e", "#9467bd")
        return {
            class_id: palette[class_id % len(palette)]
            for class_id in self.id_to_class_
        }

    def _plot_selected_class_profiles(
        self,
        class_labels: list[Any],
        *,
        title: str,
        max_sample_lines_per_class: int,
        audience: str = "Technical",
    ) -> tuple[plt.Figure, plt.Axes, list[str], np.ndarray]:
        self._require_fitted()
        layperson = _layperson_audience(audience)
        order = self._feature_order()
        y = self._profile_positions(order)
        figure, axis = self._parallel_canvas(order, title=title)
        colors = self._class_colors()

        for class_label in class_labels:
            class_id = self._class_id_for_explanation(
                class_label,
                role="display",
            )
            class_samples = self.samples_normalized_[
                self.samples_normalized_["class_id"] == class_id
            ]
            display = self._sample_for_plot(
                class_samples,
                max_sample_lines_per_class,
                self.random_state + class_id,
            )
            display_values = self._project_for_display(
                display[order].to_numpy(dtype=float),
                order,
            )
            for row in display_values:
                axis.plot(
                    row,
                    y,
                    color=colors[class_id],
                    alpha=0.025,
                    linewidth=0.7,
                )
            profile = self._global_median_profile(class_id, order).to_numpy(
                dtype=float
            )
            axis.plot(
                profile,
                y,
                color="black",
                marker="o",
                markerfacecolor=colors[class_id],
                markersize=9,
                markeredgecolor="black",
                linewidth=1.8,
                label=(
                    f"Typical {class_label}"
                    if layperson
                    else f"{class_label} Class Median"
                ),
                zorder=10,
            )
        return figure, axis, order, y

    def _class_id_for_explanation(self, class_label: Any, *, role: str) -> int:
        try:
            return int(self.class_to_id_[class_label])
        except (KeyError, TypeError) as exc:
            raise ValueError(
                f"The requested {role} class {class_label!r} has no fitted "
                f"GMM profile. Available classes are {list(self.classes_)}."
            ) from exc

    def _validate_foil_class(self, factual_class: Any, foil_class: Any) -> None:
        self._class_id_for_explanation(foil_class, role="foil")
        if foil_class == factual_class:
            raise ValueError(
                "The foil class must differ from the black-box factual class."
            )

    def _resolve_contrastive_foil(
        self,
        factual_class: Any,
        query_normalized: pd.Series,
        foil_class: Any | None,
    ) -> Any:
        if foil_class is not None:
            self._validate_foil_class(factual_class, foil_class)
            return foil_class

        weights = self.importance_weights_.loc[self.feature_names_]
        alternatives: list[tuple[float, Any]] = []
        for class_id, class_label in self.id_to_class_.items():
            if class_label == factual_class:
                continue
            profile = self._global_median_profile(
                class_id,
                self.feature_names_,
            )
            distance = float(
                np.sqrt((weights * (query_normalized - profile).pow(2)).sum())
            )
            alternatives.append((distance, class_label))
        if not alternatives:  # pragma: no cover - fit requires two classes
            raise RuntimeError("No alternative fitted class is available.")
        return min(alternatives, key=lambda item: item[0])[1]

    def _project_candidates_to_domain(
        self,
        normalized_values: np.ndarray,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Repair finite-search candidates to observed numeric domains."""

        normalized = np.clip(
            np.asarray(normalized_values, dtype=float).copy(),
            0.0,
            1.0,
        )
        raw = self.scaler_.inverse_transform(normalized)
        minima = self.scaler_.data_min_
        maxima = self.scaler_.data_max_
        raw = np.clip(raw, minima, maxima)
        for feature_index, feature in enumerate(self.feature_names_):
            feature_type = self.feature_types_[feature]
            if feature_type == "binary":
                raw[:, feature_index] = (
                    raw[:, feature_index] >= 0.5
                ).astype(float)
            elif feature_type == "integer":
                raw[:, feature_index] = np.rint(raw[:, feature_index])
            raw[:, feature_index] = np.clip(
                raw[:, feature_index],
                minima[feature_index],
                maxima[feature_index],
            )

        raw_frame = pd.DataFrame(raw, columns=self.feature_names_)
        normalized_frame = pd.DataFrame(
            self.scaler_.transform(raw_frame),
            columns=self.feature_names_,
        )
        normalized_frame.loc[:, self.feature_names_] = self._project_for_display(
            normalized_frame.to_numpy(dtype=float),
            self.feature_names_,
        )
        return raw_frame, normalized_frame

    @staticmethod
    def _sample_for_plot(
        frame: pd.DataFrame, maximum: int, random_state: int
    ) -> pd.DataFrame:
        if maximum < 1:
            raise ValueError("Maximum plotted samples must be positive.")
        if len(frame) <= maximum:
            return frame
        return frame.sample(n=maximum, random_state=random_state)

    def _project_for_display(
        self, values: np.ndarray, feature_order: list[str]
    ) -> np.ndarray:
        """Constrain plot coordinates while retaining raw analytical samples."""

        projected = np.clip(np.asarray(values, dtype=float).copy(), 0.0, 1.0)
        for column_index, feature in enumerate(feature_order):
            if self.feature_types_[feature] == "binary":
                projected[..., column_index] = (
                    projected[..., column_index] >= 0.5
                ).astype(float)
        return projected

    def _global_median_profile(
        self,
        class_id: int,
        feature_order: list[str],
    ) -> pd.Series:
        """Return the exact global median coordinates used by every plot."""

        summary = self.global_summary_[
            self.global_summary_["class_id"] == class_id
        ].set_index("feature")
        medians = summary.loc[feature_order, "median_normalized"].to_numpy(
            dtype=float
        )
        projected = self._project_for_display(medians, feature_order)
        return pd.Series(projected, index=feature_order, dtype=float)

    @staticmethod
    def _save_figure(figure: plt.Figure, output_path: str | Path | None) -> None:
        if output_path is None:
            return
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        # Force a layout pass before saving. Without it, Matplotlib can omit
        # the padded y-axis labels on the first render of the local figure.
        figure.canvas.draw()
        # A fixed canvas preserves the deliberately wide left margin used for
        # feature names and original-scale minimum labels. ``bbox_inches='tight'``
        # can incorrectly crop those artists after a local plot adjusts x-limits.
        figure.savefig(path, dpi=180, facecolor="white")

    @staticmethod
    def _format_value(value: float) -> str:
        # One decimal place matches the original figure while the CSV outputs
        # retain full precision for analysis.
        return f"{value:.1f}"

    @staticmethod
    def _profile_similarity_percent(distance: float) -> float:
        """Map normalized weighted profile distance to a bounded score."""

        return float(100.0 * (1.0 - np.clip(distance, 0.0, 1.0)))

    @staticmethod
    def _format_text_value(value: float) -> str:
        """Retain useful precision across differently scaled features."""

        magnitude = abs(float(value))
        if magnitude >= 100:
            return f"{value:.1f}"
        if magnitude >= 1:
            return f"{value:.2f}"
        return f"{value:.3f}"

    def _resolve_feature_types(self, frame: pd.DataFrame) -> dict[str, str]:
        if self.feature_types is None:
            return {feature: "continuous" for feature in self.feature_names_}

        missing = [
            feature for feature in self.feature_names_ if feature not in self.feature_types
        ]
        extra = [
            feature for feature in self.feature_types if feature not in self.feature_names_
        ]
        if missing or extra:
            raise ValueError(
                "feature_types must describe every fitted feature exactly; "
                f"missing={missing}, extra={extra}."
            )

        allowed = {"continuous", "integer", "binary"}
        unsupported = {
            feature: feature_type
            for feature, feature_type in self.feature_types.items()
            if feature_type not in allowed
        }
        if unsupported:
            raise ValueError(
                f"Unsupported feature type declarations: {unsupported}."
            )

        for feature, feature_type in self.feature_types.items():
            values = frame[feature].to_numpy(dtype=float)
            if feature_type == "binary" and not np.all(
                np.isclose(values, 0.0) | np.isclose(values, 1.0)
            ):
                raise ValueError(
                    f"Feature {feature!r} is declared binary but contains values "
                    "other than 0 and 1."
                )
            if feature_type == "integer" and not np.all(
                np.isclose(values, np.rint(values))
            ):
                raise ValueError(
                    f"Feature {feature!r} is declared integer but contains "
                    "non-integer values."
                )
        return dict(self.feature_types)

    def _validate_query(self, query: pd.DataFrame | pd.Series) -> pd.DataFrame:
        if isinstance(query, pd.Series):
            query = query.to_frame().T
        query = self._validate_frame(
            query, name="query", expected_columns=self.feature_names_
        )
        if len(query) != 1:
            raise ValueError("query must contain exactly one observation.")
        return query

    @staticmethod
    def _validate_frame(
        frame: pd.DataFrame,
        *,
        name: str,
        expected_columns: list[str] | None = None,
    ) -> pd.DataFrame:
        if not isinstance(frame, pd.DataFrame):
            raise TypeError(f"{name} must be a pandas DataFrame.")
        if frame.empty:
            raise ValueError(f"{name} must not be empty.")
        if frame.columns.has_duplicates:
            raise ValueError(f"{name} contains duplicate column names.")
        if expected_columns is not None:
            missing = [column for column in expected_columns if column not in frame]
            extra = [column for column in frame if column not in expected_columns]
            if missing or extra:
                raise ValueError(
                    f"{name} columns differ from the fitted features; "
                    f"missing={missing}, extra={extra}."
                )
            frame = frame.loc[:, expected_columns]
        non_numeric = list(frame.select_dtypes(exclude=[np.number]).columns)
        if non_numeric:
            raise TypeError(
                f"{name} currently supports numeric features only; "
                f"non-numeric columns={non_numeric}."
            )
        values = frame.to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(f"{name} contains missing or infinite values.")
        return frame.copy()

    def _validate_backend_samples(self, samples: pd.DataFrame) -> None:
        required = self.feature_names_ + ["class_id", "component"]
        missing = [column for column in required if column not in samples]
        if missing:
            raise ValueError(f"Backend samples are missing columns: {missing}")
        if not np.isfinite(samples[self.feature_names_].to_numpy(dtype=float)).all():
            raise ValueError("Backend samples contain missing or infinite values.")
        returned = set(samples["class_id"].astype(int))
        expected = set(self.id_to_class_)
        if returned != expected:
            raise ValueError(
                f"Backend returned class IDs {returned}; expected {expected}."
            )

    def _require_fitted(self) -> None:
        if not self._is_fitted:
            raise RuntimeError("Call fit before requesting explanations.")
