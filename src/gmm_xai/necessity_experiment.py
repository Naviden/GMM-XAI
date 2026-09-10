"""Minimal empirical-versus-GMM necessity experiment.

The experiment keeps the classifier, feature scaling, feature weights, held-out
queries, distance function, and neighborhood size fixed. The only change is the
source of the class-conditional reference pool: observed training rows or
samples from the fitted mclust models.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import platform
import time
from typing import Any, Iterable

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from . import __version__
from .demo import _load_dataset
from .explainer import GMMExplainer


LOGGER = logging.getLogger(__name__)


def run_necessity_experiment(
    output_dir: str | Path,
    *,
    seeds: Iterable[int] = (42, 43, 44),
    query_count: int = 100,
    sample_size_per_class: int = 1_000,
    neighbors_per_class: int = 40,
    max_components: int = 8,
    bootstrap_repeats: int = 1_000,
    random_state: int = 42,
) -> dict[str, Any]:
    """Compare empirical and GMM reference pools on held-out Rice queries."""

    seeds = tuple(dict.fromkeys(int(seed) for seed in seeds))
    if not seeds:
        raise ValueError("At least one GMM seed is required.")
    if query_count < 2:
        raise ValueError("query_count must be at least 2.")
    if sample_size_per_class < 10:
        raise ValueError("sample_size_per_class must be at least 10.")
    if neighbors_per_class < 1:
        raise ValueError("neighbors_per_class must be positive.")
    if max_components < 1:
        raise ValueError("max_components must be positive.")
    if bootstrap_repeats < 100:
        raise ValueError("bootstrap_repeats must be at least 100.")

    total_started = time.perf_counter()
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    X, y, dataset_label = _load_dataset("rice")
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        stratify=y,
        random_state=random_state,
    )

    training_started = time.perf_counter()
    model = RandomForestClassifier(
        n_estimators=100,
        random_state=random_state,
        n_jobs=1,
    ).fit(X_train, y_train)
    training_seconds = time.perf_counter() - training_started
    held_out_accuracy = float(model.score(X_test, y_test))

    base_seed = seeds[0]
    explainer = GMMExplainer(
        model,
        sample_size_per_class=sample_size_per_class,
        max_components=max_components,
        random_state=base_seed,
        importance_repeats=10,
    ).fit(X_train, X_evaluation=X_test, y_evaluation=y_test)

    feature_names = explainer.feature_names_
    background_normalized = pd.DataFrame(
        explainer.scaler_.transform(X_train),
        index=X_train.index,
        columns=feature_names,
    )
    background_predictions = np.asarray(model.predict(X_train))
    empirical_pools = {
        class_id: background_normalized.loc[
            background_predictions == class_label, feature_names
        ].to_numpy(dtype=float)
        for class_id, class_label in explainer.id_to_class_.items()
    }
    smallest_empirical_pool = min(len(pool) for pool in empirical_pools.values())
    if sample_size_per_class > smallest_empirical_pool:
        raise ValueError(
            "The size-matched design requires sample_size_per_class not to exceed "
            f"the smallest empirical class pool ({smallest_empirical_pool})."
        )

    query_indices = _stratified_query_indices(
        X_test,
        model.predict(X_test),
        query_count=query_count,
        random_state=random_state,
    )
    queries = X_test.loc[query_indices, feature_names]
    query_predictions = np.asarray(model.predict(queries))
    queries_normalized = explainer.scaler_.transform(queries)
    weights = explainer.importance_weights_.loc[feature_names].to_numpy(dtype=float)

    empirical_started = time.perf_counter()
    empirical_all_class, empirical_all_profiles, empirical_all_query = (
        _evaluate_reference_pool(
        method="empirical_all",
        seed=-1,
        pools=empirical_pools,
        queries=queries_normalized,
        query_indices=query_indices,
        query_predictions=query_predictions,
        id_to_class=explainer.id_to_class_,
        feature_names=feature_names,
        weights=weights,
        neighbors_per_class=neighbors_per_class,
        )
    )
    empirical_seconds = time.perf_counter() - empirical_started

    per_seed_rows: list[dict[str, Any]] = []
    class_frames = [empirical_all_class]
    query_frames = [empirical_all_query]
    profile_frames = [empirical_all_profiles]
    gmm_profile_frames: list[pd.DataFrame] = []
    selection_frames: list[pd.DataFrame] = []

    backend_input = background_normalized.copy()
    backend_input["class_id"] = [
        explainer.class_to_id_[label] for label in background_predictions
    ]

    for seed in seeds:
        matched_pools = _matched_empirical_pools(
            empirical_pools,
            sample_size_per_class=sample_size_per_class,
            random_state=seed,
        )
        matched_class, matched_profiles, matched_query = _evaluate_reference_pool(
            method="empirical_matched",
            seed=seed,
            pools=matched_pools,
            queries=queries_normalized,
            query_indices=query_indices,
            query_predictions=query_predictions,
            id_to_class=explainer.id_to_class_,
            feature_names=feature_names,
            weights=weights,
            neighbors_per_class=neighbors_per_class,
        )

        if seed == base_seed:
            samples = explainer.samples_normalized_.copy()
            model_selection = explainer.model_selection_.copy()
            backend_seconds = float(explainer.backend_result_.elapsed_seconds)
        else:
            backend_result = explainer.backend.fit_sample(
                backend_input,
                sample_size_per_class=sample_size_per_class,
                max_components=max_components,
                random_state=seed,
            )
            samples = backend_result.samples.copy()
            model_selection = backend_result.model_selection.copy()
            backend_seconds = float(backend_result.elapsed_seconds)

        model_selection["seed"] = seed
        model_selection["class_label"] = model_selection["class_id"].map(
            explainer.id_to_class_
        )
        selection_frames.append(model_selection)

        gmm_pools = {
            class_id: samples.loc[
                samples["class_id"].astype(int) == class_id, feature_names
            ].to_numpy(dtype=float)
            for class_id in explainer.id_to_class_
        }

        gmm_started = time.perf_counter()
        gmm_class, gmm_profiles, gmm_query = _evaluate_reference_pool(
            method="gmm",
            seed=seed,
            pools=gmm_pools,
            queries=queries_normalized,
            query_indices=query_indices,
            query_predictions=query_predictions,
            id_to_class=explainer.id_to_class_,
            feature_names=feature_names,
            weights=weights,
            neighbors_per_class=neighbors_per_class,
        )
        gmm_query_seconds = time.perf_counter() - gmm_started

        class_consistency = _gmm_class_consistency(
            samples,
            model=model,
            explainer=explainer,
        )
        values = samples[feature_names].to_numpy(dtype=float)
        out_of_bounds = (values < 0.0) | (values > 1.0)

        empirical_all_predicted = empirical_all_class.loc[
            empirical_all_class["is_predicted_class"],
            ["query_index", "mean_neighbor_distance"],
        ].rename(columns={"mean_neighbor_distance": "empirical_all_distance"})
        matched_predicted = matched_class.loc[
            matched_class["is_predicted_class"],
            ["query_index", "mean_neighbor_distance"],
        ].rename(columns={"mean_neighbor_distance": "empirical_matched_distance"})
        gmm_predicted = gmm_class.loc[
            gmm_class["is_predicted_class"],
            ["query_index", "mean_neighbor_distance"],
        ].rename(columns={"mean_neighbor_distance": "gmm_distance"})
        paired_coverage = empirical_all_predicted.merge(
            matched_predicted, on="query_index", validate="one_to_one"
        ).merge(
            gmm_predicted, on="query_index", validate="one_to_one"
        )
        matched_improvement = (
            paired_coverage["empirical_matched_distance"]
            - paired_coverage["gmm_distance"]
        ).to_numpy(dtype=float)
        ci_low, ci_high = _bootstrap_mean_interval(
            matched_improvement,
            repeats=bootstrap_repeats,
            random_state=seed,
        )

        profile_pairs_all = empirical_all_profiles.merge(
            gmm_profiles,
            on=["query_index", "class_id", "class_label", "feature"],
            suffixes=("_empirical", "_gmm"),
            validate="one_to_one",
        )
        profile_pairs_matched = matched_profiles.merge(
            gmm_profiles,
            on=["query_index", "class_id", "class_label", "feature"],
            suffixes=("_empirical", "_gmm"),
            validate="one_to_one",
        )
        profile_rmse_all = float(
            np.sqrt(
                np.mean(
                    (
                        profile_pairs_all["profile_normalized_gmm"]
                        - profile_pairs_all["profile_normalized_empirical"]
                    )
                    ** 2
                )
            )
        )
        profile_rmse_matched = float(
            np.sqrt(
                np.mean(
                    (
                        profile_pairs_matched["profile_normalized_gmm"]
                        - profile_pairs_matched["profile_normalized_empirical"]
                    )
                    ** 2
                )
            )
        )
        closest_pairs_all = empirical_all_query[
            ["query_index", "closest_class"]
        ].merge(
            gmm_query[["query_index", "closest_class"]],
            on="query_index",
            suffixes=("_empirical", "_gmm"),
            validate="one_to_one",
        )
        closest_pairs_matched = matched_query[
            ["query_index", "closest_class"]
        ].merge(
            gmm_query[["query_index", "closest_class"]],
            on="query_index",
            suffixes=("_empirical", "_gmm"),
            validate="one_to_one",
        )
        closest_agreement_all = float(
            (
                closest_pairs_all["closest_class_empirical"]
                == closest_pairs_all["closest_class_gmm"]
            ).mean()
        )
        closest_agreement_matched = float(
            (
                closest_pairs_matched["closest_class_empirical"]
                == closest_pairs_matched["closest_class_gmm"]
            ).mean()
        )

        empirical_all_mean = float(
            paired_coverage["empirical_all_distance"].mean()
        )
        empirical_matched_mean = float(
            paired_coverage["empirical_matched_distance"].mean()
        )
        gmm_mean = float(paired_coverage["gmm_distance"].mean())
        per_seed_rows.append(
            {
                "seed": seed,
                "gmm_class_consistency": class_consistency,
                "gmm_out_of_bounds_coordinate_rate": float(out_of_bounds.mean()),
                "gmm_out_of_bounds_row_rate": float(out_of_bounds.any(axis=1).mean()),
                "empirical_all_predicted_class_neighbor_distance": empirical_all_mean,
                "empirical_matched_predicted_class_neighbor_distance": empirical_matched_mean,
                "gmm_predicted_class_neighbor_distance": gmm_mean,
                "coverage_improvement_vs_all": empirical_all_mean - gmm_mean,
                "coverage_improvement_fraction_vs_all": (
                    (empirical_all_mean - gmm_mean) / empirical_all_mean
                    if empirical_all_mean > 0
                    else 0.0
                ),
                "coverage_improvement_vs_matched": empirical_matched_mean - gmm_mean,
                "coverage_improvement_fraction_vs_matched": (
                    (empirical_matched_mean - gmm_mean) / empirical_matched_mean
                    if empirical_matched_mean > 0
                    else 0.0
                ),
                "coverage_improvement_vs_matched_ci_low": ci_low,
                "coverage_improvement_vs_matched_ci_high": ci_high,
                "profile_rmse_vs_empirical_all": profile_rmse_all,
                "profile_rmse_vs_empirical_matched": profile_rmse_matched,
                "closest_class_agreement_vs_all": closest_agreement_all,
                "closest_class_agreement_vs_matched": closest_agreement_matched,
                "empirical_all_prediction_recovery": float(
                    empirical_all_query["recovers_model_prediction"].mean()
                ),
                "empirical_matched_prediction_recovery": float(
                    matched_query["recovers_model_prediction"].mean()
                ),
                "gmm_prediction_recovery": float(
                    gmm_query["recovers_model_prediction"].mean()
                ),
                "selected_component_limit_rate": float(
                    (model_selection["selected_components"] >= max_components).mean()
                ),
                "gmm_backend_seconds": backend_seconds,
                "gmm_query_seconds": gmm_query_seconds,
            }
        )
        class_frames.append(matched_class)
        class_frames.append(gmm_class)
        query_frames.append(matched_query)
        query_frames.append(gmm_query)
        profile_frames.append(matched_profiles)
        profile_frames.append(gmm_profiles)
        gmm_profile_frames.append(gmm_profiles)

    per_seed = pd.DataFrame(per_seed_rows)
    per_query_class = pd.concat(class_frames, ignore_index=True)
    per_query = pd.concat(query_frames, ignore_index=True)
    profiles = pd.concat(profile_frames, ignore_index=True)
    model_selection_all = pd.concat(selection_frames, ignore_index=True)

    gmm_profiles_all = pd.concat(gmm_profile_frames, ignore_index=True)
    profile_stability = float(
        gmm_profiles_all.groupby(
            ["query_index", "class_id", "feature"], observed=True
        )["profile_normalized"]
        .std(ddof=0)
        .mean()
    )
    total_seconds = time.perf_counter() - total_started

    summary: dict[str, Any] = {
        "design": {
            "dataset": dataset_label,
            "training_rows": int(len(X_train)),
            "held_out_rows": int(len(X_test)),
            "queries": int(len(query_indices)),
            "features": int(len(feature_names)),
            "classes": int(len(explainer.classes_)),
            "gmm_seeds": list(seeds),
            "gmm_samples_per_class": sample_size_per_class,
            "neighbors_per_class": neighbors_per_class,
            "max_components": max_components,
            "bootstrap_repeats": bootstrap_repeats,
            "data_model_split_seed": random_state,
            "held_out_accuracy": held_out_accuracy,
        },
        "environment": {
            "project_version": __version__,
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
            "pandas_version": pd.__version__,
            "scikit_learn_version": sklearn.__version__,
            "r_version": str(model_selection_all.iloc[0]["r_version"]),
            "mclust_version": str(model_selection_all.iloc[0]["mclust_version"]),
        },
        "results_mean_across_seeds": {
            column: float(per_seed[column].mean())
            for column in per_seed.columns
            if column != "seed"
        },
        "results_std_across_seeds": {
            column: float(per_seed[column].std(ddof=0))
            for column in per_seed.columns
            if column != "seed"
        },
        "gmm_profile_coordinate_stability_std": profile_stability,
        "timings": {
            "classifier_training_seconds": training_seconds,
            "empirical_query_seconds": empirical_seconds,
            "total_experiment_seconds": total_seconds,
        },
    }

    per_seed.to_csv(output / "per_seed_metrics.csv", index=False)
    per_query.to_csv(output / "per_query_metrics.csv", index=False)
    per_query_class.to_csv(output / "per_query_class_metrics.csv", index=False)
    profiles.to_csv(output / "profiles.csv", index=False)
    model_selection_all.to_csv(output / "model_selection.csv", index=False)
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (output / "REPORT.md").write_text(
        _render_report(summary, per_seed), encoding="utf-8"
    )

    LOGGER.info(
        "GMM necessity experiment completed in %.3f seconds; results written to %s",
        total_seconds,
        output.resolve(),
    )
    return summary


def _stratified_query_indices(
    X_test: pd.DataFrame,
    predictions: np.ndarray,
    *,
    query_count: int,
    random_state: int,
) -> list[int]:
    count = min(query_count, len(X_test))
    if count == len(X_test):
        return [int(index) for index in X_test.index]
    selected, _ = train_test_split(
        X_test.index.to_numpy(),
        train_size=count,
        stratify=predictions,
        random_state=random_state,
    )
    return [int(index) for index in selected]


def _matched_empirical_pools(
    pools: dict[int, np.ndarray],
    *,
    sample_size_per_class: int,
    random_state: int,
) -> dict[int, np.ndarray]:
    """Subsample observed pools to the same per-class size as the GMM pools."""

    generator = np.random.default_rng(random_state)
    matched: dict[int, np.ndarray] = {}
    for class_id, pool in pools.items():
        count = min(sample_size_per_class, len(pool))
        indices = generator.choice(len(pool), size=count, replace=False)
        matched[class_id] = pool[indices]
    return matched


def _evaluate_reference_pool(
    *,
    method: str,
    seed: int,
    pools: dict[int, np.ndarray],
    queries: np.ndarray,
    query_indices: list[int],
    query_predictions: np.ndarray,
    id_to_class: dict[int, Any],
    feature_names: list[str],
    weights: np.ndarray,
    neighbors_per_class: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    class_rows: list[dict[str, Any]] = []
    profile_rows: list[dict[str, Any]] = []
    query_rows: list[dict[str, Any]] = []

    for query_index, query, prediction in zip(
        query_indices, queries, query_predictions
    ):
        query_class_rows: list[dict[str, Any]] = []
        for class_id, class_label in id_to_class.items():
            pool = pools[class_id]
            if len(pool) == 0:
                raise ValueError(f"Reference pool for class {class_label!r} is empty.")
            squared = np.sum(weights * (pool - query) ** 2, axis=1)
            count = min(neighbors_per_class, len(pool))
            nearest_indices = np.argsort(squared, kind="stable")[:count]
            nearest_distances = np.sqrt(squared[nearest_indices])
            profile = np.median(pool[nearest_indices], axis=0)
            profile_distance = float(
                np.sqrt(np.sum(weights * (profile - query) ** 2))
            )
            row = {
                "method": method,
                "seed": seed,
                "query_index": query_index,
                "query_prediction": prediction,
                "class_id": class_id,
                "class_label": class_label,
                "is_predicted_class": bool(class_label == prediction),
                "minimum_neighbor_distance": float(nearest_distances.min()),
                "mean_neighbor_distance": float(nearest_distances.mean()),
                "profile_distance": profile_distance,
                "neighbors": count,
            }
            class_rows.append(row)
            query_class_rows.append(row)
            for feature, value in zip(feature_names, profile):
                profile_rows.append(
                    {
                        "method": method,
                        "seed": seed,
                        "query_index": query_index,
                        "class_id": class_id,
                        "class_label": class_label,
                        "feature": feature,
                        "profile_normalized": float(value),
                    }
                )

        closest = min(query_class_rows, key=lambda item: item["mean_neighbor_distance"])
        query_rows.append(
            {
                "method": method,
                "seed": seed,
                "query_index": query_index,
                "query_prediction": prediction,
                "closest_class": closest["class_label"],
                "recovers_model_prediction": bool(
                    closest["class_label"] == prediction
                ),
            }
        )

    return (
        pd.DataFrame(class_rows),
        pd.DataFrame(profile_rows),
        pd.DataFrame(query_rows),
    )


def _gmm_class_consistency(
    samples: pd.DataFrame,
    *,
    model: RandomForestClassifier,
    explainer: GMMExplainer,
) -> float:
    normalized = samples[explainer.feature_names_].to_numpy(dtype=float)
    original = pd.DataFrame(
        explainer.scaler_.inverse_transform(normalized),
        columns=explainer.feature_names_,
    )
    predictions = np.asarray(model.predict(original))
    intended = np.asarray(
        [explainer.id_to_class_[int(value)] for value in samples["class_id"]]
    )
    return float(np.mean(predictions == intended))


def _bootstrap_mean_interval(
    values: np.ndarray,
    *,
    repeats: int,
    random_state: int,
) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or len(values) < 2:
        raise ValueError("Bootstrap input must contain at least two values.")
    generator = np.random.default_rng(random_state)
    indices = generator.integers(0, len(values), size=(repeats, len(values)))
    means = values[indices].mean(axis=1)
    low, high = np.quantile(means, [0.025, 0.975])
    return float(low), float(high)


def _render_report(summary: dict[str, Any], per_seed: pd.DataFrame) -> str:
    design = summary["design"]
    means = summary["results_mean_across_seeds"]
    matched_gain = means["coverage_improvement_fraction_vs_matched"]
    all_intervals_negative = bool(
        (per_seed["coverage_improvement_vs_matched_ci_high"] < 0.0).all()
    )
    interval_statement = (
        "The paired 95% bootstrap interval is below zero for every seed."
        if all_intervals_negative
        else "At least one paired 95% bootstrap interval includes or exceeds zero."
    )
    lines = [
        "# Minimal GMM-necessity experiment",
        "",
        "The experiment changes only the class-conditional reference pool: observed",
        "training rows versus GMM-generated rows. Queries are held out from both.",
        "",
        "## Design",
        "",
        f"- Dataset: {design['dataset']}",
        f"- Held-out accuracy: {design['held_out_accuracy']:.4f}",
        f"- Queries: {design['queries']}",
        f"- GMM seeds: {', '.join(str(seed) for seed in design['gmm_seeds'])}",
        f"- Samples per class: {design['gmm_samples_per_class']}",
        f"- Neighbors per class: {design['neighbors_per_class']}",
        "",
        "## Mean results",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| GMM class consistency | {means['gmm_class_consistency']:.4f} |",
        f"| GMM out-of-bounds row rate | {means['gmm_out_of_bounds_row_rate']:.4f} |",
        f"| Empirical-all predicted-class distance | {means['empirical_all_predicted_class_neighbor_distance']:.4f} |",
        f"| Empirical-matched predicted-class distance | {means['empirical_matched_predicted_class_neighbor_distance']:.4f} |",
        f"| GMM predicted-class distance | {means['gmm_predicted_class_neighbor_distance']:.4f} |",
        f"| Coverage improvement versus all observations | {means['coverage_improvement_fraction_vs_all']:.4f} |",
        f"| Coverage improvement versus size-matched observations | {means['coverage_improvement_fraction_vs_matched']:.4f} |",
        f"| Profile RMSE versus empirical-all | {means['profile_rmse_vs_empirical_all']:.4f} |",
        f"| Closest-class agreement versus empirical-all | {means['closest_class_agreement_vs_all']:.4f} |",
        f"| Empirical-all prediction recovery | {means['empirical_all_prediction_recovery']:.4f} |",
        f"| Empirical-matched prediction recovery | {means['empirical_matched_prediction_recovery']:.4f} |",
        f"| GMM prediction recovery | {means['gmm_prediction_recovery']:.4f} |",
        f"| Models selecting the component limit | {means['selected_component_limit_rate']:.4f} |",
        "",
        "Positive coverage improvement means GMM neighborhoods are closer. The",
        "size-matched baseline isolates representation quality; the all-observations",
        "baseline tests whether a GMM is useful when the complete dataset is available.",
        "A gain supports the GMM layer only when class consistency is high and",
        "out-of-bounds generation is acceptably low.",
        "",
        "## Preliminary interpretation",
        "",
        (
            f"On this configuration, the GMM changes size-matched neighborhood "
            f"coverage by {matched_gain:+.1%}. {interval_statement}"
        ),
        (
            f"Generated samples retain their intended predicted class in "
            f"{means['gmm_class_consistency']:.1%} of cases, while "
            f"{means['gmm_out_of_bounds_row_rate']:.1%} of generated rows contain "
            "at least one out-of-range feature."
        ),
        (
            f"The result {'does not support' if matched_gain <= 0 else 'supports'} "
            "a coverage-based necessity claim for the GMM layer on this Rice setup."
        ),
        (
            f"Because {means['selected_component_limit_rate']:.1%} of fitted models "
            "select the configured component limit, a larger-component sensitivity "
            "run is required before treating this as a final conclusion."
        ),
        "This single-dataset experiment is diagnostic evidence, not a general claim.",
        "",
        "## Per-seed results",
        "",
        _per_seed_markdown(per_seed),
        "",
    ]
    return "\n".join(lines)


def _per_seed_markdown(per_seed: pd.DataFrame) -> str:
    columns = [
        "seed",
        "gmm_class_consistency",
        "gmm_out_of_bounds_row_rate",
        "coverage_improvement_fraction_vs_all",
        "coverage_improvement_fraction_vs_matched",
        "profile_rmse_vs_empirical_all",
        "closest_class_agreement_vs_all",
        "gmm_prediction_recovery",
    ]
    headers = [
        "Seed",
        "Class consistency",
        "OOB rows",
        "Gain vs all",
        "Gain vs matched",
        "Profile RMSE",
        "Closest agreement",
        "Prediction recovery",
    ]
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join("---:" for _ in headers) + "|",
    ]
    for row in per_seed[columns].itertuples(index=False, name=None):
        formatted = [str(int(row[0]))] + [f"{float(value):.4f}" for value in row[1:]]
        lines.append("| " + " | ".join(formatted) + " |")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compare empirical and GMM reference pools on held-out queries."
    )
    parser.add_argument("--output-dir", default="artifacts/necessity")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--queries", type=int, default=100)
    parser.add_argument("--sample-size", type=int, default=1_000)
    parser.add_argument("--neighbors", type=int, default=40)
    parser.add_argument("--max-components", type=int, default=8)
    parser.add_argument("--bootstrap-repeats", type=int, default=1_000)
    parser.add_argument("--seed", type=int, default=42, help="Data/model split seed.")
    parser.add_argument(
        "--log-level",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        default="INFO",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s | %(levelname)s | %(message)s",
    )
    run_necessity_experiment(
        args.output_dir,
        seeds=args.seeds,
        query_count=args.queries,
        sample_size_per_class=args.sample_size,
        neighbors_per_class=args.neighbors,
        max_components=args.max_components,
        bootstrap_repeats=args.bootstrap_repeats,
        random_state=args.seed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
