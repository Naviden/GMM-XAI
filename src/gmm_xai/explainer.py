"""Unified global and local explanations built from class-conditional GMMs."""

from __future__ import annotations

from dataclasses import dataclass
import logging
from pathlib import Path
import time
from typing import Any

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.preprocessing import MinMaxScaler

from .backend import BackendResult, MclustBackend


LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class LocalExplanation:
    """Structured result for one contrastive local explanation."""

    query: pd.Series
    query_normalized: pd.Series
    predicted_class: Any
    closest_profile_class: Any
    distances: pd.DataFrame
    contributions: pd.DataFrame
    profiles: pd.DataFrame
    neighbor_samples: pd.DataFrame


class GMMExplainer:
    """Explain a fitted tabular classifier using per-prediction GMMs.

    Global explanations summarize the entire sampled class distribution.
    Local explanations compare a query with the nearest synthetic neighborhood
    from each class-conditional mixture. The implementation currently supports
    finite numeric pandas DataFrames and classification models exposing
    ``predict``.
    """

    def __init__(
        self,
        model: Any,
        *,
        backend: MclustBackend | None = None,
        sample_size_per_class: int = 1_000,
        max_components: int = 10,
        random_state: int = 42,
        importance_repeats: int = 10,
        interval: tuple[float, float] = (0.025, 0.975),
    ) -> None:
        if sample_size_per_class < 10:
            raise ValueError("sample_size_per_class must be at least 10.")
        if max_components < 1:
            raise ValueError("max_components must be at least 1.")
        if importance_repeats < 1:
            raise ValueError("importance_repeats must be at least 1.")
        if not (0 <= interval[0] < 0.5 < interval[1] <= 1):
            raise ValueError("interval must straddle 0.5 and remain within [0, 1].")

        self.model = model
        self.backend = backend or MclustBackend()
        self.sample_size_per_class = sample_size_per_class
        self.max_components = max_components
        self.random_state = random_state
        self.importance_repeats = importance_repeats
        self.interval = interval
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
        if (X_evaluation is None) != (y_evaluation is None):
            raise ValueError(
                "X_evaluation and y_evaluation must be supplied together."
            )
        if not hasattr(self.model, "predict"):
            raise TypeError("model must expose a predict method.")

        self.feature_names_ = list(X_background.columns)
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

    def explain_local(
        self, query: pd.DataFrame | pd.Series, *, neighbors_per_class: int = 50
    ) -> LocalExplanation:
        """Explain one query through its nearest GMM neighborhood per class."""

        self._require_fitted()
        if neighbors_per_class < 1:
            raise ValueError("neighbors_per_class must be positive.")
        query_frame = self._validate_query(query)
        query_values = query_frame.iloc[0]
        query_normalized_values = self.scaler_.transform(query_frame)[0]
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

            profile = nearest[self.feature_names_].median(axis=0)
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
            ["mean_neighbor_distance", "profile_distance"], ignore_index=True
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

    def plot_global(
        self,
        output_path: str | Path | None = None,
        *,
        max_sample_lines_per_class: int = 1_000,
    ) -> tuple[plt.Figure, plt.Axes]:
        """Draw global class distributions and medians as parallel profiles."""

        self._require_fitted()
        order = self._feature_order()
        y = self._profile_positions(order)
        figure, axis = self._parallel_canvas(
            order,
            title="Global GMM Class Profiles",
        )

        colors = self._class_colors()
        for class_id, class_label in self.id_to_class_.items():
            class_samples = self.samples_normalized_[
                self.samples_normalized_["class_id"] == class_id
            ]
            display = self._sample_for_plot(
                class_samples, max_sample_lines_per_class, self.random_state + class_id
            )
            display_values = np.clip(
                display[order].to_numpy(dtype=float), 0.0, 1.0
            )
            for row in display_values:
                axis.plot(row, y, color=colors[class_id], alpha=0.025, linewidth=0.7)

            summary = self.global_summary_[
                self.global_summary_["class_id"] == class_id
            ].set_index("feature")
            medians = summary.loc[order, "median_normalized"].to_numpy(dtype=float)
            axis.plot(
                medians,
                y,
                color="black",
                marker="o",
                markerfacecolor=colors[class_id],
                markersize=9,
                markeredgecolor="black",
                linewidth=1.8,
                label=f"{class_label} Class Median",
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
    ) -> tuple[plt.Figure, plt.Axes]:
        """Draw a query over the sampled class distributions and medians.

        The complete class distributions provide the same visual context as the
        original Rice experiment. Machine-readable local distances and feature
        contributions remain based on the nearest per-class neighborhoods.
        """

        self._require_fitted()
        order = self._feature_order()
        y = self._profile_positions(order)
        figure, axis = self._parallel_canvas(
            order,
            title="Line Plot of Points",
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
            display_values = np.clip(
                display[order].to_numpy(dtype=float), 0.0, 1.0
            )
            for row in display_values:
                axis.plot(row, y, color=colors[class_id], alpha=0.025, linewidth=0.7)

            summary = self.global_summary_[
                self.global_summary_["class_id"] == class_id
            ].set_index("feature")
            profile = summary.loc[order, "median_normalized"].to_numpy(dtype=float)
            axis.plot(
                profile,
                y,
                color="black",
                marker="o",
                markerfacecolor=colors[class_id],
                markersize=9,
                markeredgecolor="black",
                linewidth=1.8,
                label=f"{class_label} Class Median",
                zorder=10,
            )

        query = explanation.query_normalized.loc[order].to_numpy(dtype=float)
        axis.plot(
            query,
            y,
            color="#ffff00",
            marker="o",
            markersize=10,
            markeredgecolor="black",
            linewidth=2.0,
            label="Query",
            zorder=11,
        )
        x_min = min(-0.8, float(np.nanmin(query)) - 0.05)
        x_max = max(1.2, float(np.nanmax(query)) + 0.05)
        axis.set_xlim(x_min, x_max)
        axis.legend(loc="lower center", ncol=min(len(self.classes_) + 1, 4))
        self._save_figure(figure, output_path)
        return figure, axis

    def _feature_importance(
        self,
        X_background: pd.DataFrame,
        *,
        X_evaluation: pd.DataFrame | None,
        y_evaluation: pd.Series | pd.DataFrame | np.ndarray | None,
    ) -> tuple[pd.Series, str]:
        if X_evaluation is not None:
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
                "held-out permutation importance",
            )

        values = getattr(self.model, "feature_importances_", None)
        if values is not None and len(values) == len(self.feature_names_):
            return (
                pd.Series(values, index=self.feature_names_, dtype=float),
                "model feature_importances_",
            )
        return (
            pd.Series(np.ones(len(self.feature_names_)), index=self.feature_names_),
            "uniform fallback; no evaluation data or model-native importance",
        )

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

    @staticmethod
    def _sample_for_plot(
        frame: pd.DataFrame, maximum: int, random_state: int
    ) -> pd.DataFrame:
        if maximum < 1:
            raise ValueError("Maximum plotted samples must be positive.")
        if len(frame) <= maximum:
            return frame
        return frame.sample(n=maximum, random_state=random_state)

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
