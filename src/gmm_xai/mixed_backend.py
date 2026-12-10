"""Pure-Python mixtures for class-conditional mixed tabular data.

The reference :mod:`gmm_xai.backend` delegates continuous Gaussian mixtures
to R/mclust.  This module provides the complementary backend needed when a
table contains nominal variables.  Within each black-box-predicted class it
fits a finite mixture whose component likelihood factorises into a Gaussian
block for numeric features and independent categorical emissions::

    p(x) = sum_k pi_k N(x_num | mu_k, Sigma_k)
                         prod_j Cat(x_cat[j] | theta[k, j]).

The factorisation is conditional on the latent component; numeric--categorical
and categorical--categorical dependence can therefore still be represented
through the mixture.  No one-hot values are exposed in generated samples.
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
import math
import time
from typing import Any, Mapping, Sequence
import warnings

import numpy as np
import pandas as pd
from scipy.special import logsumexp
from sklearn.cluster import KMeans


LOGGER = logging.getLogger(__name__)


class MixedMixtureBackendError(RuntimeError):
    """Raised when no valid mixed-mixture fit can be obtained."""


@dataclass(frozen=True)
class MixedFeatureSchema:
    """Validated feature roles and category domains used by the backend."""

    feature_order: tuple[str, ...]
    numeric_features: tuple[str, ...]
    categorical_features: tuple[str, ...]
    category_levels: Mapping[str, tuple[Any, ...]]
    class_order: tuple[Any, ...]


@dataclass(frozen=True)
class MixedBackendResult:
    """Results of fitting and sampling all class-conditional mixtures.

    ``samples``, ``components``, ``model_selection``, ``elapsed_seconds``,
    ``stdout``, and ``stderr`` deliberately mirror the conceptual surface of
    :class:`gmm_xai.backend.BackendResult`.  The two additional tables expose
    candidate-model diagnostics and categorical emission probabilities.
    Array-valued component parameters are retained as Python tuples so that
    original category labels never need to be stringified.
    """

    samples: pd.DataFrame
    components: pd.DataFrame
    model_selection: pd.DataFrame
    candidate_models: pd.DataFrame
    categorical_probabilities: pd.DataFrame
    elapsed_seconds: float
    stdout: str
    stderr: str
    schema: MixedFeatureSchema


@dataclass
class _FittedMixture:
    weights: np.ndarray
    means: np.ndarray
    covariances: np.ndarray
    categorical_probabilities: tuple[np.ndarray, ...]
    log_likelihood: float
    converged: bool
    n_iter: int
    effective_membership: np.ndarray


class MixedMixtureBackend:
    """Fit class-conditional Gaussian--categorical mixtures by joint EM.

    Parameters
    ----------
    covariance_type:
        ``"diag"`` or ``"full"`` covariance for the numeric block.
    n_init:
        Number of deterministic-seeded initialisations for each candidate
        component count.  The highest-likelihood converged fit is retained.
    max_iter, tol:
        EM iteration limit and relative log-likelihood tolerance.
    reg_covar:
        Positive diagonal regularisation for every Gaussian covariance.
    dirichlet_alpha:
        Positive symmetric pseudo-count for categorical emissions.
    min_component_weight:
        Fits containing a component below this weight are rejected.  This
        prevents numerically empty components from winning BIC.

    Notes
    -----
    Candidate starts that reach ``max_iter`` without satisfying ``tol`` are
    inadmissible for BIC selection.  Selecting a lower BIC from a
    non-converged fit would make the component-count comparison unreliable;
    if no start converges, the candidate is recorded as failed.
    """

    def __init__(
        self,
        *,
        covariance_type: str = "diag",
        n_init: int = 5,
        max_iter: int = 300,
        tol: float = 1e-5,
        reg_covar: float = 1e-6,
        dirichlet_alpha: float = 1.0,
        min_component_weight: float = 1e-6,
    ) -> None:
        if covariance_type not in {"diag", "full"}:
            raise ValueError("covariance_type must be either 'diag' or 'full'.")
        if n_init < 1:
            raise ValueError("n_init must be at least 1.")
        if max_iter < 1:
            raise ValueError("max_iter must be at least 1.")
        if not np.isfinite(tol) or tol <= 0:
            raise ValueError("tol must be a positive finite number.")
        if not np.isfinite(reg_covar) or reg_covar <= 0:
            raise ValueError("reg_covar must be a positive finite number.")
        if not np.isfinite(dirichlet_alpha) or dirichlet_alpha <= 0:
            raise ValueError("dirichlet_alpha must be a positive finite number.")
        if (
            not np.isfinite(min_component_weight)
            or min_component_weight <= 0
            or min_component_weight >= 1
        ):
            raise ValueError("min_component_weight must lie strictly between 0 and 1.")

        self.covariance_type = covariance_type
        self.n_init = int(n_init)
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.reg_covar = float(reg_covar)
        self.dirichlet_alpha = float(dirichlet_alpha)
        self.min_component_weight = float(min_component_weight)

    def validate_input(
        self,
        data: pd.DataFrame,
        *,
        numeric_features: Sequence[str] | None = None,
        categorical_features: Sequence[str] | None = None,
        feature_types: Mapping[str, str] | None = None,
        sample_size_per_class: int = 1_000,
        max_components: int = 10,
        fixed_components: int | None = None,
    ) -> MixedFeatureSchema:
        """Validate an input table and return its explicit mixed-data schema.

        Feature roles can be supplied as two name lists or as a mapping.  In
        a mapping, ``continuous``, ``integer``, and ``numeric`` are numeric;
        ``categorical``, ``nominal``, and ``binary`` are categorical.  If no
        roles are supplied, numeric pandas dtypes are inferred as numeric and
        all other dtypes as categorical.  Explicit roles are recommended for
        integer-coded nominal variables.
        """

        if not isinstance(data, pd.DataFrame):
            raise TypeError("data must be a pandas DataFrame.")
        if data.columns.has_duplicates:
            raise ValueError("Backend input columns must be unique.")
        if "class_id" not in data.columns:
            raise ValueError("Backend input must contain a class_id column.")
        if data.columns[-1] != "class_id":
            raise ValueError("class_id must be the final backend input column.")
        if sample_size_per_class < 10:
            raise ValueError("sample_size_per_class must be at least 10.")
        if max_components < 1:
            raise ValueError("max_components must be at least 1.")
        if fixed_components is not None and fixed_components < 1:
            raise ValueError("fixed_components must be at least 1 when supplied.")

        feature_order = tuple(str(column) for column in data.columns[:-1])
        if not feature_order:
            raise ValueError("At least one feature is required.")
        if tuple(data.columns[:-1]) != feature_order:
            raise ValueError("Feature column names must be strings.")

        numeric, categorical = self._resolve_feature_roles(
            data,
            feature_order,
            numeric_features=numeric_features,
            categorical_features=categorical_features,
            feature_types=feature_types,
        )

        for feature in numeric:
            if not pd.api.types.is_numeric_dtype(data[feature].dtype):
                raise TypeError(f"Numeric feature {feature!r} must have a numeric dtype.")
            values = data[feature].to_numpy(dtype=float)
            if not np.isfinite(values).all():
                raise ValueError(
                    f"Numeric feature {feature!r} contains missing or infinite values."
                )

        category_levels: dict[str, tuple[Any, ...]] = {}
        for feature in categorical:
            series = data[feature]
            if series.isna().any():
                raise ValueError(f"Categorical feature {feature!r} contains missing values.")
            if isinstance(series.dtype, pd.CategoricalDtype):
                levels = tuple(series.cat.categories.tolist())
            else:
                levels = tuple(pd.unique(series).tolist())
            if not levels:
                raise ValueError(f"Categorical feature {feature!r} has no levels.")
            try:
                if len(set(levels)) != len(levels):
                    raise ValueError(f"Categorical feature {feature!r} has duplicate levels.")
            except TypeError as exc:
                raise TypeError(
                    f"Categorical feature {feature!r} must use hashable labels."
                ) from exc
            category_levels[feature] = levels

        class_series = data["class_id"]
        if class_series.isna().any():
            raise ValueError("class_id must not contain missing values.")
        class_order = tuple(pd.unique(class_series).tolist())
        if not class_order:
            raise ValueError("At least one observed class is required.")
        class_counts = class_series.value_counts(sort=False, dropna=False)
        too_small = class_counts[class_counts < 3]
        if not too_small.empty:
            labels = ", ".join(repr(label) for label in too_small.index.tolist())
            raise ValueError(f"Every class needs at least three rows; too small: {labels}.")
        if fixed_components is not None:
            smallest_class = int(class_counts.min())
            if fixed_components > smallest_class - 1:
                raise ValueError(
                    "fixed_components must not exceed the smallest class size minus one."
                )

        return MixedFeatureSchema(
            feature_order=feature_order,
            numeric_features=numeric,
            categorical_features=categorical,
            category_levels=category_levels,
            class_order=class_order,
        )

    def fit_sample(
        self,
        data: pd.DataFrame,
        *,
        numeric_features: Sequence[str] | None = None,
        categorical_features: Sequence[str] | None = None,
        feature_types: Mapping[str, str] | None = None,
        sample_size_per_class: int = 1_000,
        max_components: int = 10,
        fixed_components: int | None = None,
        random_state: int = 42,
    ) -> MixedBackendResult:
        """Fit one mixture per ``class_id`` and draw typed synthetic rows."""

        if not isinstance(random_state, (int, np.integer)):
            raise TypeError("random_state must be an integer.")
        if int(random_state) < 0:
            raise ValueError("random_state must be non-negative.")
        schema = self.validate_input(
            data,
            numeric_features=numeric_features,
            categorical_features=categorical_features,
            feature_types=feature_types,
            sample_size_per_class=sample_size_per_class,
            max_components=max_components,
            fixed_components=fixed_components,
        )

        started = time.perf_counter()
        sample_frames: list[pd.DataFrame] = []
        component_rows: list[dict[str, Any]] = []
        categorical_rows: list[dict[str, Any]] = []
        selection_rows: list[dict[str, Any]] = []
        candidate_rows: list[dict[str, Any]] = []
        log_lines: list[str] = []

        for class_index, class_id in enumerate(schema.class_order):
            class_mask = data["class_id"] == class_id
            class_data = data.loc[class_mask, list(schema.feature_order)]
            numeric_matrix = self._numeric_matrix(class_data, schema)
            categorical_matrix = self._categorical_matrix(class_data, schema)
            observations = len(class_data)
            candidates = (
                [int(fixed_components)]
                if fixed_components is not None
                else list(range(1, min(int(max_components), observations - 1) + 1))
            )

            class_started = time.perf_counter()
            successful: list[tuple[int, _FittedMixture, int, float]] = []
            for n_components in candidates:
                candidate_started = time.perf_counter()
                fit, successful_starts = self._fit_candidate(
                    numeric_matrix,
                    categorical_matrix,
                    category_sizes=tuple(
                        len(schema.category_levels[name])
                        for name in schema.categorical_features
                    ),
                    n_components=n_components,
                    random_state=int(random_state),
                    class_index=class_index,
                )
                candidate_seconds = time.perf_counter() - candidate_started
                if fit is None:
                    candidate_rows.append(
                        {
                            "class_id": class_id,
                            "n_components": n_components,
                            "covariance_type": self.covariance_type,
                            "log_likelihood": np.nan,
                            "bic": np.inf,
                            "n_parameters": self._parameter_count(
                                n_components,
                                len(schema.numeric_features),
                                tuple(
                                    len(schema.category_levels[name])
                                    for name in schema.categorical_features
                                ),
                            ),
                            "converged": False,
                            "n_iter": self.max_iter,
                            "successful_starts": 0,
                            "total_starts": 1 if n_components == 1 else self.n_init,
                            "fit_seconds": candidate_seconds,
                            "selected": False,
                        }
                    )
                    continue

                n_parameters = self._parameter_count(
                    n_components,
                    len(schema.numeric_features),
                    tuple(
                        len(schema.category_levels[name])
                        for name in schema.categorical_features
                    ),
                )
                bic = -2.0 * fit.log_likelihood + n_parameters * math.log(observations)
                successful.append((n_components, fit, n_parameters, bic))
                candidate_rows.append(
                    {
                        "class_id": class_id,
                        "n_components": n_components,
                        "covariance_type": self.covariance_type,
                        "log_likelihood": fit.log_likelihood,
                        "bic": bic,
                        "n_parameters": n_parameters,
                        "converged": fit.converged,
                        "n_iter": fit.n_iter,
                        "successful_starts": successful_starts,
                        "total_starts": 1 if n_components == 1 else self.n_init,
                        "fit_seconds": candidate_seconds,
                        "selected": False,
                    }
                )

            if not successful:
                raise MixedMixtureBackendError(
                    f"No valid mixture fit was obtained for class {class_id!r}."
                )
            selected_components, selected_fit, n_parameters, selected_bic = min(
                successful, key=lambda item: item[3]
            )
            for row in candidate_rows:
                if (
                    self._labels_equal(row["class_id"], class_id)
                    and row["n_components"] == selected_components
                ):
                    row["selected"] = True

            class_fit_seconds = time.perf_counter() - class_started

            sample_rng = np.random.default_rng(
                np.random.SeedSequence([int(random_state), 99173, class_index])
            )
            sample_frames.append(
                self._sample_class(
                    selected_fit,
                    schema,
                    class_id=class_id,
                    sample_size=sample_size_per_class,
                    rng=sample_rng,
                )
            )

            for component in range(selected_components):
                component_rows.append(
                    {
                        "class_id": class_id,
                        "component": component + 1,
                        "weight": float(selected_fit.weights[component]),
                        "effective_membership": float(
                            selected_fit.effective_membership[component]
                        ),
                        "numeric_features": schema.numeric_features,
                        "numeric_mean": tuple(
                            float(value) for value in selected_fit.means[component]
                        ),
                        "numeric_covariance": tuple(
                            tuple(float(value) for value in row)
                            for row in selected_fit.covariances[component]
                        ),
                        "categorical_features": schema.categorical_features,
                        "covariance_type": self.covariance_type,
                    }
                )
                for cat_index, feature in enumerate(schema.categorical_features):
                    levels = schema.category_levels[feature]
                    probabilities = selected_fit.categorical_probabilities[cat_index][
                        component
                    ]
                    for level_index, (level, probability) in enumerate(
                        zip(levels, probabilities, strict=True)
                    ):
                        categorical_rows.append(
                            {
                                "class_id": class_id,
                                "component": component + 1,
                                "weight": float(selected_fit.weights[component]),
                                "feature": feature,
                                "level_index": level_index,
                                "level": level,
                                "probability": float(probability),
                            }
                        )

            selection_rows.append(
                {
                    "class_id": class_id,
                    "observations": observations,
                    "numeric_features": len(schema.numeric_features),
                    "categorical_features": len(schema.categorical_features),
                    "selected_components": selected_components,
                    "component_mode": (
                        "fixed" if fixed_components is not None else "bic_selected"
                    ),
                    "component_candidates": ";".join(map(str, candidates)),
                    "covariance_model": self.covariance_type,
                    "bic": selected_bic,
                    "log_likelihood": selected_fit.log_likelihood,
                    "n_parameters": n_parameters,
                    "sample_size": sample_size_per_class,
                    "seed": int(random_state),
                    "fit_seconds": class_fit_seconds,
                    "converged": selected_fit.converged,
                    "n_iter": selected_fit.n_iter,
                    "backend": "python_gaussian_categorical_em",
                }
            )
            line = (
                f"class_id={class_id!r} observations={observations} "
                f"components={selected_components} covariance={self.covariance_type} "
                f"bic={selected_bic:.6f} seconds={class_fit_seconds:.3f}"
            )
            log_lines.append(line)
            LOGGER.info("mixed backend %s", line)

        samples = pd.concat(sample_frames, ignore_index=True)
        samples = samples[
            [*schema.feature_order, "class_id", "component"]
        ]
        self._restore_output_dtypes(samples, data, schema)
        elapsed = time.perf_counter() - started
        LOGGER.info("mixed backend completed in %.3f seconds", elapsed)

        candidate_frame = pd.DataFrame(candidate_rows)
        return MixedBackendResult(
            samples=samples,
            components=pd.DataFrame(component_rows),
            model_selection=pd.DataFrame(selection_rows),
            candidate_models=candidate_frame,
            categorical_probabilities=pd.DataFrame(
                categorical_rows,
                columns=[
                    "class_id",
                    "component",
                    "weight",
                    "feature",
                    "level_index",
                    "level",
                    "probability",
                ],
            ),
            elapsed_seconds=elapsed,
            stdout="\n".join(log_lines),
            stderr="",
            schema=schema,
        )

    @staticmethod
    def _resolve_feature_roles(
        data: pd.DataFrame,
        feature_order: tuple[str, ...],
        *,
        numeric_features: Sequence[str] | None,
        categorical_features: Sequence[str] | None,
        feature_types: Mapping[str, str] | None,
    ) -> tuple[tuple[str, ...], tuple[str, ...]]:
        if feature_types is not None:
            if numeric_features is not None or categorical_features is not None:
                raise ValueError(
                    "Use feature_types or numeric/categorical feature lists, not both."
                )
            if set(feature_types) != set(feature_order):
                raise ValueError("feature_types must define every feature exactly once.")
            numeric_kinds = {"numeric", "continuous", "integer"}
            categorical_kinds = {"categorical", "nominal", "binary"}
            unknown = {
                str(kind)
                for kind in feature_types.values()
                if str(kind).lower() not in numeric_kinds | categorical_kinds
            }
            if unknown:
                raise ValueError(f"Unsupported feature types: {sorted(unknown)!r}.")
            numeric = tuple(
                feature
                for feature in feature_order
                if str(feature_types[feature]).lower() in numeric_kinds
            )
            categorical = tuple(
                feature
                for feature in feature_order
                if str(feature_types[feature]).lower() in categorical_kinds
            )
            return numeric, categorical

        if numeric_features is None and categorical_features is None:
            numeric = tuple(
                feature
                for feature in feature_order
                if pd.api.types.is_numeric_dtype(data[feature].dtype)
                and not pd.api.types.is_bool_dtype(data[feature].dtype)
            )
            categorical = tuple(
                feature for feature in feature_order if feature not in numeric
            )
            return numeric, categorical

        provided_numeric = (
            None if numeric_features is None else tuple(numeric_features)
        )
        provided_categorical = (
            None if categorical_features is None else tuple(categorical_features)
        )
        if provided_numeric is None:
            categorical = provided_categorical or ()
            numeric = tuple(
                feature for feature in feature_order if feature not in categorical
            )
        elif provided_categorical is None:
            numeric = provided_numeric
            categorical = tuple(
                feature for feature in feature_order if feature not in numeric
            )
        else:
            numeric = provided_numeric
            categorical = provided_categorical

        if len(set(numeric)) != len(numeric) or len(set(categorical)) != len(categorical):
            raise ValueError("Feature role lists must not contain duplicates.")
        overlap = set(numeric) & set(categorical)
        if overlap:
            raise ValueError(f"Feature roles overlap: {sorted(overlap)!r}.")
        supplied = set(numeric) | set(categorical)
        expected = set(feature_order)
        if supplied != expected:
            missing = sorted(expected - supplied)
            extra = sorted(supplied - expected)
            raise ValueError(
                f"Feature roles must cover the input exactly; missing={missing!r}, "
                f"extra={extra!r}."
            )
        # Canonicalise role order to input-column order.  This prevents the
        # caller's list ordering from silently changing model geometry.
        numeric_set = set(numeric)
        categorical_set = set(categorical)
        return (
            tuple(feature for feature in feature_order if feature in numeric_set),
            tuple(feature for feature in feature_order if feature in categorical_set),
        )

    @staticmethod
    def _numeric_matrix(
        frame: pd.DataFrame, schema: MixedFeatureSchema
    ) -> np.ndarray:
        if not schema.numeric_features:
            return np.empty((len(frame), 0), dtype=float)
        return frame.loc[:, list(schema.numeric_features)].to_numpy(dtype=float)

    @staticmethod
    def _categorical_matrix(
        frame: pd.DataFrame, schema: MixedFeatureSchema
    ) -> np.ndarray:
        if not schema.categorical_features:
            return np.empty((len(frame), 0), dtype=np.int64)
        encoded = np.empty((len(frame), len(schema.categorical_features)), dtype=np.int64)
        for column_index, feature in enumerate(schema.categorical_features):
            mapping = {
                level: level_index
                for level_index, level in enumerate(schema.category_levels[feature])
            }
            try:
                encoded[:, column_index] = frame[feature].map(mapping).to_numpy(
                    dtype=np.int64
                )
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Categorical feature {feature!r} contains an undeclared level."
                ) from exc
        return encoded

    def _fit_candidate(
        self,
        numeric: np.ndarray,
        categorical: np.ndarray,
        *,
        category_sizes: tuple[int, ...],
        n_components: int,
        random_state: int,
        class_index: int,
    ) -> tuple[_FittedMixture | None, int]:
        total_starts = 1 if n_components == 1 else self.n_init
        best: _FittedMixture | None = None
        successful_starts = 0
        for start_index in range(total_starts):
            seed = np.random.SeedSequence(
                [random_state, 104729, class_index, n_components, start_index]
            )
            rng = np.random.default_rng(seed)
            try:
                responsibilities = self._initial_responsibilities(
                    numeric,
                    categorical,
                    category_sizes=category_sizes,
                    n_components=n_components,
                    rng=rng,
                )
                fit = self._em(
                    numeric,
                    categorical,
                    category_sizes=category_sizes,
                    responsibilities=responsibilities,
                )
            except (FloatingPointError, np.linalg.LinAlgError, ValueError):
                continue
            if (
                not np.isfinite(fit.log_likelihood)
                or np.min(fit.weights) < self.min_component_weight
                or not fit.converged
            ):
                continue
            successful_starts += 1
            if best is None or fit.log_likelihood > best.log_likelihood:
                best = fit
        return best, successful_starts

    def _initial_responsibilities(
        self,
        numeric: np.ndarray,
        categorical: np.ndarray,
        *,
        category_sizes: tuple[int, ...],
        n_components: int,
        rng: np.random.Generator,
    ) -> np.ndarray:
        observations = numeric.shape[0]
        if n_components == 1:
            return np.ones((observations, 1), dtype=float)

        blocks: list[np.ndarray] = []
        if numeric.shape[1]:
            scale = numeric.std(axis=0)
            scale = np.where(scale > 0, scale, 1.0)
            blocks.append((numeric - numeric.mean(axis=0)) / scale)
        for column_index, n_levels in enumerate(category_sizes):
            one_hot = np.eye(n_levels, dtype=float)[categorical[:, column_index]]
            # Give each original categorical variable approximately one unit
            # of total scale regardless of its number of levels.
            blocks.append(one_hot / math.sqrt(max(n_levels, 1)))
        initial_matrix = np.concatenate(blocks, axis=1)
        seed = int(rng.integers(0, np.iinfo(np.int32).max))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            labels = KMeans(
                n_clusters=n_components,
                n_init=1,
                random_state=seed,
            ).fit_predict(initial_matrix)
        if np.unique(labels).size != n_components:
            # K-means can collapse when rows are duplicated.  A deterministic
            # seeded partition still gives EM a valid non-empty start.
            labels = rng.permutation(observations) % n_components
        epsilon = 1e-3
        responsibilities = np.full(
            (observations, n_components), epsilon / n_components, dtype=float
        )
        responsibilities[np.arange(observations), labels] += 1.0 - epsilon
        return responsibilities

    def _em(
        self,
        numeric: np.ndarray,
        categorical: np.ndarray,
        *,
        category_sizes: tuple[int, ...],
        responsibilities: np.ndarray,
    ) -> _FittedMixture:
        weights, means, covariances, cat_probabilities, membership = self._m_step(
            numeric,
            categorical,
            category_sizes=category_sizes,
            responsibilities=responsibilities,
        )
        previous = -np.inf
        converged = False
        log_likelihood = -np.inf
        n_iter = 0
        for iteration in range(1, self.max_iter + 1):
            log_joint = self._log_joint(
                numeric,
                categorical,
                weights=weights,
                means=means,
                covariances=covariances,
                categorical_probabilities=cat_probabilities,
            )
            normalisers = logsumexp(log_joint, axis=1)
            if not np.isfinite(normalisers).all():
                raise FloatingPointError("Non-finite mixture likelihood.")
            log_likelihood = float(normalisers.sum())
            responsibilities = np.exp(log_joint - normalisers[:, None])
            weights, means, covariances, cat_probabilities, membership = self._m_step(
                numeric,
                categorical,
                category_sizes=category_sizes,
                responsibilities=responsibilities,
            )
            n_iter = iteration
            if np.isfinite(previous):
                change = abs(log_likelihood - previous)
                if change <= self.tol * (1.0 + abs(previous)):
                    converged = True
                    break
            previous = log_likelihood

        # Evaluate the final M-step parameters so BIC and candidate comparisons
        # refer to exactly the parameters returned and sampled.
        final_joint = self._log_joint(
            numeric,
            categorical,
            weights=weights,
            means=means,
            covariances=covariances,
            categorical_probabilities=cat_probabilities,
        )
        log_likelihood = float(logsumexp(final_joint, axis=1).sum())
        return _FittedMixture(
            weights=weights,
            means=means,
            covariances=covariances,
            categorical_probabilities=cat_probabilities,
            log_likelihood=log_likelihood,
            converged=converged,
            n_iter=n_iter,
            effective_membership=membership,
        )

    def _m_step(
        self,
        numeric: np.ndarray,
        categorical: np.ndarray,
        *,
        category_sizes: tuple[int, ...],
        responsibilities: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[np.ndarray, ...], np.ndarray]:
        observations, n_components = responsibilities.shape
        membership = responsibilities.sum(axis=0)
        if np.any(membership <= np.finfo(float).eps):
            raise FloatingPointError("An empty mixture component was produced.")
        weights = membership / observations

        n_numeric = numeric.shape[1]
        means = np.empty((n_components, n_numeric), dtype=float)
        covariances = np.empty((n_components, n_numeric, n_numeric), dtype=float)
        if n_numeric:
            means = responsibilities.T @ numeric / membership[:, None]
            for component in range(n_components):
                centered = numeric - means[component]
                weighted = centered * responsibilities[:, component, None]
                if self.covariance_type == "diag":
                    variance = (weighted * centered).sum(axis=0) / membership[component]
                    variance = np.maximum(variance, 0.0) + self.reg_covar
                    covariances[component] = np.diag(variance)
                else:
                    covariance = weighted.T @ centered / membership[component]
                    covariance = 0.5 * (covariance + covariance.T)
                    covariance.flat[:: n_numeric + 1] += self.reg_covar
                    covariances[component] = covariance

        categorical_probabilities: list[np.ndarray] = []
        for column_index, n_levels in enumerate(category_sizes):
            probabilities = np.empty((n_components, n_levels), dtype=float)
            for level in range(n_levels):
                mask = (categorical[:, column_index] == level).astype(float)
                probabilities[:, level] = responsibilities.T @ mask
            probabilities += self.dirichlet_alpha
            probabilities /= (
                membership[:, None] + self.dirichlet_alpha * n_levels
            )
            categorical_probabilities.append(probabilities)
        return (
            weights,
            means,
            covariances,
            tuple(categorical_probabilities),
            membership,
        )

    def _log_joint(
        self,
        numeric: np.ndarray,
        categorical: np.ndarray,
        *,
        weights: np.ndarray,
        means: np.ndarray,
        covariances: np.ndarray,
        categorical_probabilities: tuple[np.ndarray, ...],
    ) -> np.ndarray:
        observations = numeric.shape[0]
        n_components = weights.size
        result = np.broadcast_to(
            np.log(np.maximum(weights, np.finfo(float).tiny)),
            (observations, n_components),
        ).copy()

        n_numeric = numeric.shape[1]
        if n_numeric:
            normalising_constant = n_numeric * math.log(2.0 * math.pi)
            for component in range(n_components):
                difference = numeric - means[component]
                covariance = covariances[component]
                if self.covariance_type == "diag":
                    variance = np.diag(covariance)
                    log_determinant = float(np.log(variance).sum())
                    mahalanobis = (difference * difference / variance).sum(axis=1)
                else:
                    cholesky = self._stable_cholesky(covariance)
                    log_determinant = 2.0 * float(np.log(np.diag(cholesky)).sum())
                    solved = np.linalg.solve(cholesky, difference.T).T
                    mahalanobis = (solved * solved).sum(axis=1)
                result[:, component] += -0.5 * (
                    normalising_constant + log_determinant + mahalanobis
                )

        for column_index, probabilities in enumerate(categorical_probabilities):
            codes = categorical[:, column_index]
            result += np.log(
                np.maximum(probabilities[:, codes].T, np.finfo(float).tiny)
            )
        return result

    def _stable_cholesky(self, covariance: np.ndarray) -> np.ndarray:
        try:
            return np.linalg.cholesky(covariance)
        except np.linalg.LinAlgError:
            eigenvalues, eigenvectors = np.linalg.eigh(covariance)
            repaired = (eigenvectors * np.maximum(eigenvalues, self.reg_covar)) @ (
                eigenvectors.T
            )
            return np.linalg.cholesky(repaired)

    def _sample_class(
        self,
        fit: _FittedMixture,
        schema: MixedFeatureSchema,
        *,
        class_id: Any,
        sample_size: int,
        rng: np.random.Generator,
    ) -> pd.DataFrame:
        component_codes = rng.choice(
            fit.weights.size, size=sample_size, p=fit.weights
        )
        output: dict[str, Any] = {}
        if schema.numeric_features:
            numeric_output = np.empty(
                (sample_size, len(schema.numeric_features)), dtype=float
            )
            for component in range(fit.weights.size):
                positions = np.flatnonzero(component_codes == component)
                if not positions.size:
                    continue
                if self.covariance_type == "diag":
                    standard_deviation = np.sqrt(
                        np.diag(fit.covariances[component])
                    )
                    numeric_output[positions] = rng.normal(
                        loc=fit.means[component],
                        scale=standard_deviation,
                        size=(positions.size, len(schema.numeric_features)),
                    )
                else:
                    numeric_output[positions] = rng.multivariate_normal(
                        mean=fit.means[component],
                        cov=fit.covariances[component],
                        size=positions.size,
                        check_valid="raise",
                    )
            for column_index, feature in enumerate(schema.numeric_features):
                output[feature] = numeric_output[:, column_index]

        for cat_index, feature in enumerate(schema.categorical_features):
            levels = np.empty(len(schema.category_levels[feature]), dtype=object)
            levels[:] = schema.category_levels[feature]
            values = np.empty(sample_size, dtype=object)
            probabilities = fit.categorical_probabilities[cat_index]
            for component in range(fit.weights.size):
                positions = np.flatnonzero(component_codes == component)
                if positions.size:
                    values[positions] = rng.choice(
                        levels,
                        size=positions.size,
                        p=probabilities[component],
                    )
            output[feature] = values

        class_values = np.empty(sample_size, dtype=object)
        class_values[:] = [class_id] * sample_size
        output["class_id"] = class_values
        output["component"] = component_codes + 1
        frame = pd.DataFrame(output)
        return frame[[*schema.feature_order, "class_id", "component"]]

    def _parameter_count(
        self,
        n_components: int,
        n_numeric: int,
        category_sizes: tuple[int, ...],
    ) -> int:
        covariance_parameters = (
            n_numeric
            if self.covariance_type == "diag"
            else n_numeric * (n_numeric + 1) // 2
        )
        categorical_parameters = sum(size - 1 for size in category_sizes)
        return int(
            (n_components - 1)
            + n_components
            * (n_numeric + covariance_parameters + categorical_parameters)
        )

    @staticmethod
    def _restore_output_dtypes(
        samples: pd.DataFrame,
        source: pd.DataFrame,
        schema: MixedFeatureSchema,
    ) -> None:
        for feature in schema.categorical_features:
            source_dtype = source[feature].dtype
            if isinstance(source_dtype, pd.CategoricalDtype):
                samples[feature] = pd.Categorical(
                    samples[feature],
                    categories=source[feature].cat.categories,
                    ordered=source[feature].cat.ordered,
                )
            else:
                try:
                    samples[feature] = samples[feature].astype(source_dtype)
                except (TypeError, ValueError):
                    # Values are sampled from the original domain, so retaining
                    # object dtype is safer than coercing labels through strings.
                    pass
        class_dtype = source["class_id"].dtype
        if isinstance(class_dtype, pd.CategoricalDtype):
            samples["class_id"] = pd.Categorical(
                samples["class_id"],
                categories=source["class_id"].cat.categories,
                ordered=source["class_id"].cat.ordered,
            )
        else:
            try:
                samples["class_id"] = samples["class_id"].astype(class_dtype)
            except (TypeError, ValueError):
                pass

    @staticmethod
    def _labels_equal(left: Any, right: Any) -> bool:
        try:
            return bool(left == right)
        except (TypeError, ValueError):
            return False


__all__ = [
    "MixedBackendResult",
    "MixedFeatureSchema",
    "MixedMixtureBackend",
    "MixedMixtureBackendError",
]
