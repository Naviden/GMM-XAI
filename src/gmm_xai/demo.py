"""Self-contained end-to-end demonstrations for the GMM-XAI pipeline."""

from __future__ import annotations

import argparse
from importlib.resources import files
import json
import logging
from pathlib import Path
import platform
import time

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from . import __version__
from .backend import MclustBackend
from .explainer import GMMExplainer


LOGGER = logging.getLogger(__name__)


def run_demo(
    output_dir: str | Path,
    *,
    dataset: str = "rice",
    sample_size_per_class: int = 1_000,
    max_components: int = 4,
    random_state: int = 42,
    query_index: int | None = None,
) -> dict[str, object]:
    """Run the complete training and explanation pipeline and save artifacts."""

    total_started = time.perf_counter()
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    X, y, dataset_label = _load_dataset(dataset)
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
    )
    model.fit(X_train, y_train)
    training_seconds = time.perf_counter() - training_started
    accuracy = float(model.score(X_test, y_test))
    LOGGER.info(
        "Black-box training completed in %.3f seconds; held-out accuracy=%.4f",
        training_seconds,
        accuracy,
    )

    backend = MclustBackend()
    backend_version = backend.check_available()
    explainer = GMMExplainer(
        model,
        backend=backend,
        sample_size_per_class=sample_size_per_class,
        max_components=max_components,
        random_state=random_state,
        importance_repeats=10,
    ).fit(X, X_evaluation=X_test, y_evaluation=y_test)

    global_summary = explainer.explain_global()
    if query_index is None:
        query_index = 4 if dataset == "rice" else int(X_test.index[0])
    if query_index not in X.index:
        raise ValueError(
            f"query_index={query_index} is not present in the {dataset} dataset."
        )
    query = X.loc[[query_index]]
    local = explainer.explain_local(query, neighbors_per_class=40)
    global_text = explainer.explain_global_text()
    local_text = explainer.explain_local_text(
        local,
        instance_label=query_index,
    )

    global_summary.to_csv(output / "global_explanation.csv", index=False)
    (output / "global_explanation.txt").write_text(
        global_text + "\n", encoding="utf-8"
    )
    local.distances.to_csv(output / "local_distances.csv", index=False)
    local.contributions.to_csv(output / "local_contributions.csv", index=False)
    (output / "local_explanation.txt").write_text(
        local_text + "\n", encoding="utf-8"
    )
    explainer.model_selection_.to_csv(output / "model_selection.csv", index=False)
    query.to_csv(output / "query.csv", index=False)

    global_figure, _ = explainer.plot_global(output / "global_explanation.png")
    local_figure, _ = explainer.plot_local(local, output / "local_explanation.png")
    plt.close(global_figure)
    plt.close(local_figure)

    total_seconds = time.perf_counter() - total_started
    metrics: dict[str, object] = {
        "project_version": __version__,
        "python_version": platform.python_version(),
        "r_backend": backend_version,
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "scikit_learn_version": sklearn.__version__,
        "matplotlib_version": matplotlib.__version__,
        "dataset": dataset_label,
        "training_rows": int(len(X_train)),
        "background_rows": int(len(X)),
        "evaluation_rows": int(len(X_test)),
        "features": int(X.shape[1]),
        "classes": int(y.nunique()),
        "held_out_accuracy": accuracy,
        "random_state": random_state,
        "sample_size_per_class": sample_size_per_class,
        "max_components": max_components,
        "query_index": int(query_index),
        "training_seconds": training_seconds,
        **explainer.timings_,
        "total_experiment_seconds": total_seconds,
    }
    (output / "run_metrics.json").write_text(
        json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    LOGGER.info("Full experiment completed in %.3f seconds", total_seconds)
    LOGGER.info("Artifacts written to %s", output.resolve())
    return metrics


def _load_dataset(dataset: str) -> tuple[pd.DataFrame, pd.Series, str]:
    if dataset == "rice":
        data_root = files("gmm_xai").joinpath("data")
        with data_root.joinpath("rice_X.csv").open("r", encoding="utf-8") as stream:
            X = pd.read_csv(stream)
        with data_root.joinpath("rice_y.csv").open("r", encoding="utf-8") as stream:
            y = pd.read_csv(stream).iloc[:, 0]
        y.name = "Class"
        return X, y, "UCI Rice (Cammeo and Osmancik), dataset 545"

    if dataset == "iris":
        data = load_iris(as_frame=True)
        X = data.data.copy()
        y = pd.Series(
            data.target_names[data.target.to_numpy()],
            index=data.target.index,
            name="species",
        )
        return X, y, "scikit-learn Iris"

    raise ValueError(f"Unsupported demo dataset: {dataset!r}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run a reproducible local and global GMM-XAI demonstration."
    )
    parser.add_argument(
        "--output-dir",
        default="artifacts/demo",
        help="Directory for figures, tables, and timing metadata.",
    )
    parser.add_argument(
        "--dataset",
        choices=("rice", "iris"),
        default="rice",
        help="The canonical Rice demo is the default; Iris is a smaller alternative.",
    )
    parser.add_argument("--sample-size", type=int, default=1_000)
    parser.add_argument("--max-components", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--query-index",
        type=int,
        default=None,
        help="Dataset row to explain (default: 4 for Rice).",
    )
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
    run_demo(
        args.output_dir,
        dataset=args.dataset,
        sample_size_per_class=args.sample_size,
        max_components=args.max_components,
        random_state=args.seed,
        query_index=args.query_index,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
