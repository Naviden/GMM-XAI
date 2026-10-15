"""Core experiment engine for the interactive GMM-XAI research gym."""

from __future__ import annotations

from dataclasses import dataclass
from importlib.resources import files
import logging
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import pandas as pd
from sklearn.datasets import (
    fetch_openml,
    load_breast_cancer,
    load_iris,
    load_wine,
    make_classification,
)
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .explainer import (
    ContrastiveExplanation,
    CounterfactualExplanation,
    GMMExplainer,
    LocalExplanation,
)


LOGGER = logging.getLogger(__name__)

DATASET_NAMES = (
    "Synthetic",
    "Rice (UCI)",
    "Iris",
    "Breast cancer Wisconsin",
    "Wine",
    "Titanic (OpenML)",
)
DATASET_SIZES = {
    "Rice (UCI)": 3_810,
    "Iris": 150,
    "Breast cancer Wisconsin": 569,
    "Wine": 178,
    "Titanic (OpenML)": 1_309,
}
DATASET_CLASS_LABELS = {
    "Rice (UCI)": ("Cammeo", "Osmancik"),
    "Iris": ("setosa", "versicolor", "virginica"),
    "Breast cancer Wisconsin": ("malignant", "benign"),
    "Wine": ("class_0", "class_1", "class_2"),
    "Titanic (OpenML)": ("Did not survive", "Survived"),
}
DATASET_DESCRIPTIONS = {
    "Rice (UCI)": (
        "3,810 grains, seven continuous morphological measurements, two varieties."
    ),
    "Iris": "150 flowers, four continuous measurements, three species.",
    "Breast cancer Wisconsin": (
        "569 tumors, ten interpretable continuous measurements, two diagnoses."
    ),
    "Wine": "178 wines, 13 continuous measurements, three cultivars.",
    "Titanic (OpenML)": (
        "1,309 passengers, six numeric/binary predictors, two survival outcomes. "
        "The first use downloads the public OpenML dataset and caches it locally."
    ),
}

BLACK_BOXES = (
    "Random forest",
    "Gradient boosting",
    "Logistic regression",
    "RBF support vector machine",
)
EXPLANATION_TYPES = (
    "Local plain-fact",
    "Global plain-fact",
    "Counterfactual",
    "Contrastive",
)
EXPLANATION_AUDIENCES = (
    "Technical",
    "Layperson",
)


def _layperson_audience(audience: str) -> bool:
    """Validate an explanation audience and return whether it is lay-facing."""

    if audience not in EXPLANATION_AUDIENCES:
        raise ValueError(
            f"explanation_audience must be one of {EXPLANATION_AUDIENCES}."
        )
    return audience == "Layperson"


@dataclass(frozen=True)
class SyntheticDatasetConfig:
    """Configuration for a synthetic or built-in research-gym dataset."""

    dataset_name: str = "Synthetic"
    n_samples: int = 500
    continuous_features: int = 4
    integer_features: int = 2
    binary_features: int = 1
    n_classes: int = 2
    class_separation: float = 1.5
    label_noise: float = 0.03
    random_state: int = 42

    @property
    def n_features(self) -> int:
        return (
            self.continuous_features
            + self.integer_features
            + self.binary_features
        )


@dataclass(frozen=True)
class GymExperimentConfig:
    """Model and explanation controls for one gym run."""

    black_box: str = "Random forest"
    explanation_type: str = "Local plain-fact"
    explanation_audience: str = "Technical"
    sample_size_per_class: int = 500
    max_components: int = 6
    neighbors_per_class: int = 40
    lime_num_samples: int = 2_000
    query_position: int = 0
    foil_class: str | None = None
    random_state: int = 42


@dataclass(frozen=True)
class LimeLocalExplanation:
    """LIME baseline for the same local target explained by GMM-XAI."""

    query: pd.Series
    predicted_class: Any
    predicted_probability: float
    surrogate_prediction: float
    surrogate_score: float
    intercept: float
    contributions: pd.DataFrame


@dataclass(frozen=True)
class BlackBoxDecisionExplanation:
    """Model-specific trace of how one black-box output was computed."""

    model_name: str
    predicted_class: Any
    predicted_probability: float
    baseline_probability: float | None
    text: str
    class_scores: pd.DataFrame
    feature_evidence: pd.DataFrame


@dataclass
class GymRunResult:
    """In-memory outputs from a complete gym experiment."""

    dataset_config: SyntheticDatasetConfig
    experiment_config: GymExperimentConfig
    X: pd.DataFrame
    y: pd.Series
    feature_types: dict[str, str]
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    model: Any
    explainer: GMMExplainer
    accuracy: float
    global_summary: pd.DataFrame
    global_text: str
    local: LocalExplanation | None
    local_text: str | None
    black_box_decision: BlackBoxDecisionExplanation | None
    lime: LimeLocalExplanation | None
    counterfactual: CounterfactualExplanation | None
    counterfactual_text: str | None
    contrastive: ContrastiveExplanation | None
    contrastive_text: str | None
    query_index: Any | None
    domain_diagnostics: pd.DataFrame
    class_fidelity: pd.DataFrame
    timings: dict[str, float]


def generate_synthetic_dataset(
    config: SyntheticDatasetConfig,
) -> tuple[pd.DataFrame, pd.Series, dict[str, str]]:
    """Generate numeric data with declared continuous, integer, and binary types."""

    _validate_dataset_config(config)
    informative = min(
        config.n_features,
        max(2, math.ceil(math.log2(config.n_classes))),
    )
    redundant = min(
        config.n_features - informative,
        max(0, config.n_features // 4),
    )
    values, labels = make_classification(
        n_samples=config.n_samples,
        n_features=config.n_features,
        n_informative=informative,
        n_redundant=redundant,
        n_repeated=0,
        n_classes=config.n_classes,
        n_clusters_per_class=1,
        class_sep=config.class_separation,
        flip_y=config.label_noise,
        shuffle=True,
        random_state=config.random_state,
    )

    columns: dict[str, np.ndarray] = {}
    feature_types: dict[str, str] = {}
    column_index = 0

    for feature_index in range(config.continuous_features):
        name = f"continuous_{feature_index + 1}"
        columns[name] = values[:, column_index]
        feature_types[name] = "continuous"
        column_index += 1

    for feature_index in range(config.integer_features):
        name = f"integer_{feature_index + 1}"
        source = values[:, column_index]
        source_range = float(np.ptp(source))
        if np.isclose(source_range, 0.0):
            scaled = np.zeros_like(source)
        else:
            scaled = 20.0 * (source - source.min()) / source_range
        columns[name] = np.rint(scaled).astype(int)
        feature_types[name] = "integer"
        column_index += 1

    for feature_index in range(config.binary_features):
        name = f"binary_{feature_index + 1}"
        source = values[:, column_index]
        columns[name] = (source >= np.median(source)).astype(int)
        feature_types[name] = "binary"
        column_index += 1

    X = pd.DataFrame(columns)
    y = pd.Series(
        [f"Class {label}" for label in labels],
        index=X.index,
        name="target",
    )
    return X, y, feature_types


def class_labels_for_dataset(
    dataset_name: str,
    *,
    synthetic_classes: int,
) -> tuple[str, ...]:
    """Return the class labels exposed by one gym dataset."""

    if dataset_name == "Synthetic":
        return tuple(f"Class {index}" for index in range(synthetic_classes))
    try:
        return DATASET_CLASS_LABELS[dataset_name]
    except KeyError as exc:
        raise ValueError(
            f"dataset_name must be one of {DATASET_NAMES}."
        ) from exc


def load_gym_dataset(
    config: SyntheticDatasetConfig,
) -> tuple[pd.DataFrame, pd.Series, dict[str, str]]:
    """Load and normalize the schema of one selectable gym dataset."""

    _validate_dataset_config(config)
    if config.dataset_name == "Synthetic":
        return generate_synthetic_dataset(config)
    if config.dataset_name == "Rice (UCI)":
        data_root = files("gmm_xai").joinpath("data")
        with data_root.joinpath("rice_X.csv").open(
            "r", encoding="utf-8"
        ) as stream:
            X = pd.read_csv(stream).astype(float)
        with data_root.joinpath("rice_y.csv").open(
            "r", encoding="utf-8"
        ) as stream:
            y = pd.read_csv(stream).iloc[:, 0].rename("target")
        feature_types = {feature: "continuous" for feature in X.columns}
        return X, y, feature_types
    if config.dataset_name == "Iris":
        return _load_sklearn_dataset(load_iris)
    if config.dataset_name == "Breast cancer Wisconsin":
        selected_features = [
            "mean radius",
            "mean texture",
            "mean perimeter",
            "mean area",
            "mean smoothness",
            "worst radius",
            "worst texture",
            "worst perimeter",
            "worst area",
            "worst concave points",
        ]
        return _load_sklearn_dataset(
            load_breast_cancer,
            selected_features=selected_features,
        )
    if config.dataset_name == "Wine":
        return _load_sklearn_dataset(load_wine)
    if config.dataset_name == "Titanic (OpenML)":
        return _load_titanic_dataset()
    raise ValueError(f"dataset_name must be one of {DATASET_NAMES}.")


def _load_sklearn_dataset(
    loader: Any,
    *,
    selected_features: list[str] | None = None,
) -> tuple[pd.DataFrame, pd.Series, dict[str, str]]:
    bunch = loader(as_frame=True)
    X = bunch.data.copy()
    if selected_features is not None:
        X = X.loc[:, selected_features]
    X = X.astype(float).reset_index(drop=True)
    target_names = [str(value) for value in bunch.target_names]
    y = pd.Series(
        [target_names[int(value)] for value in bunch.target],
        name="target",
    )
    feature_types = {feature: "continuous" for feature in X.columns}
    return X, y, feature_types


def _load_titanic_dataset(
) -> tuple[pd.DataFrame, pd.Series, dict[str, str]]:
    data_home = Path.home() / ".cache" / "gmm_xai" / "scikit_learn_data"
    try:
        bunch = fetch_openml(
            data_id=40945,
            data_home=data_home,
            as_frame=True,
            parser="auto",
        )
    except Exception as exc:
        raise RuntimeError(
            "Titanic could not be loaded from OpenML. The first use requires "
            "an internet connection; subsequent runs use the local cache."
        ) from exc

    raw = bunch.data
    X = pd.DataFrame(index=raw.index)
    numeric_columns = {
        "passenger_class": ("pclass", "integer"),
        "age": ("age", "continuous"),
        "siblings_spouses": ("sibsp", "integer"),
        "parents_children": ("parch", "integer"),
        "fare": ("fare", "continuous"),
    }
    feature_types: dict[str, str] = {}
    for output_name, (source_name, feature_type) in numeric_columns.items():
        values = pd.to_numeric(raw[source_name], errors="coerce")
        if values.notna().sum() == 0:
            raise RuntimeError(f"Titanic feature {source_name!r} has no numeric values.")
        values = values.fillna(values.median())
        if feature_type == "integer":
            values = values.round()
        X[output_name] = values.astype(float)
        feature_types[output_name] = feature_type

    sex = raw["sex"].astype("string").str.lower()
    unexpected_sex = set(sex.dropna().unique()) - {"female", "male"}
    if unexpected_sex:
        raise RuntimeError(
            f"Titanic contains unsupported sex labels: {sorted(unexpected_sex)}."
        )
    X.insert(1, "female", sex.map({"male": 0.0, "female": 1.0}).fillna(0.0))
    feature_types = {
        "passenger_class": "integer",
        "female": "binary",
        "age": "continuous",
        "siblings_spouses": "integer",
        "parents_children": "integer",
        "fare": "continuous",
    }

    target = bunch.target.astype("string")
    target_mapping = {"0": "Did not survive", "1": "Survived"}
    unexpected_target = set(target.dropna().unique()) - set(target_mapping)
    if unexpected_target or target.isna().any():
        raise RuntimeError("Titanic contains unsupported or missing target labels.")
    y = target.map(target_mapping).rename("target")
    X = X.reset_index(drop=True)
    y = y.reset_index(drop=True)
    return X, y, feature_types


def build_black_box(name: str, *, random_state: int) -> Any:
    """Build one of the gym's deterministic classifier choices."""

    if name == "Random forest":
        return RandomForestClassifier(
            n_estimators=150,
            random_state=random_state,
            n_jobs=1,
        )
    if name == "Gradient boosting":
        return GradientBoostingClassifier(random_state=random_state)
    if name == "Logistic regression":
        return make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=1_000, random_state=random_state),
        )
    if name == "RBF support vector machine":
        return make_pipeline(
            StandardScaler(),
            SVC(kernel="rbf", probability=True, random_state=random_state),
        )
    raise ValueError(f"Unsupported black box: {name!r}. Choose from {BLACK_BOXES}.")


def explain_black_box_decision(
    model: Any,
    query: pd.DataFrame,
    *,
    model_name: str,
    audience: str = "Technical",
) -> BlackBoxDecisionExplanation:
    """Build a deterministic, model-specific account of one prediction."""

    if len(query) != 1:
        raise ValueError("A black-box decision explanation requires one query row.")
    if not hasattr(model, "predict_proba") or not hasattr(model, "classes_"):
        raise TypeError("The gym decision explanation requires class probabilities.")
    layperson = _layperson_audience(audience)

    classes = list(model.classes_)
    predicted_class = model.predict(query)[0]
    predicted_position = classes.index(predicted_class)
    probabilities = np.asarray(model.predict_proba(query)[0], dtype=float)
    class_scores = pd.DataFrame(
        {
            "class_label": classes,
            "probability": probabilities,
            "probability_percent": 100.0 * probabilities,
        }
    )
    class_scores = class_scores.sort_values(
        "probability", ascending=False, kind="stable", ignore_index=True
    )
    predicted_probability = float(probabilities[predicted_position])

    if model_name == "Random forest":
        return _explain_random_forest_decision(
            model,
            query,
            predicted_class=predicted_class,
            predicted_position=predicted_position,
            predicted_probability=predicted_probability,
            class_scores=class_scores,
            audience=audience,
        )

    decision_scores = _decision_scores(model, query, classes)
    if decision_scores is not None:
        score_mapping = dict(zip(classes, decision_scores, strict=True))
        class_scores["decision_score"] = class_scores["class_label"].map(
            score_mapping
        )

    runner_up = class_scores[class_scores["class_label"] != predicted_class].iloc[0]
    if layperson:
        comparison = (
            f"The model gives {predicted_class} "
            f"{100.0 * predicted_probability:.1f}% support, compared with "
            f"{float(runner_up['probability_percent']):.1f}% for "
            f"{runner_up['class_label']}."
        )
    else:
        comparison = (
            f"{predicted_class} has a reported probability of "
            f"{100.0 * predicted_probability:.1f}%, compared with "
            f"{float(runner_up['probability_percent']):.1f}% for "
            f"{runner_up['class_label']}."
        )
    feature_evidence = pd.DataFrame()
    baseline_probability: float | None = None

    if model_name == "Gradient boosting":
        if layperson:
            text = (
                f"The model selected {predicted_class}. It builds its answer in "
                "stages: each small decision tree adjusts the running score, and "
                f"the final scores determine the result. {comparison}"
            )
        else:
            text = (
                f"The gradient-boosting classifier selected {predicted_class}. It "
                "adds the outputs of sequential decision trees to form class scores "
                f"and transforms those scores into probabilities. {comparison}"
            )
    elif model_name == "Logistic regression":
        estimator = model.steps[-1][1]
        transformed = np.asarray(model[:-1].transform(query), dtype=float)[0]
        if len(classes) == 2:
            sign = 1.0 if predicted_position == 1 else -1.0
            coefficients = sign * np.asarray(estimator.coef_[0], dtype=float)
        else:
            coefficients = np.asarray(
                estimator.coef_[predicted_position], dtype=float
            )
        contributions = coefficients * transformed
        feature_evidence = pd.DataFrame(
            {
                "feature": query.columns,
                "query_value": query.iloc[0].to_numpy(dtype=float),
                "standardized_value": transformed,
                "coefficient": coefficients,
                "linear_score_contribution": contributions,
                "effect": np.where(
                    contributions >= 0,
                    f"Supports {predicted_class}",
                    f"Opposes {predicted_class}",
                ),
            }
        )
        feature_evidence["absolute_contribution"] = feature_evidence[
            "linear_score_contribution"
        ].abs()
        feature_evidence = feature_evidence.sort_values(
            "absolute_contribution",
            ascending=False,
            kind="stable",
            ignore_index=True,
        )
        supporters = feature_evidence[
            feature_evidence["linear_score_contribution"] > 0
        ].head(3)
        support_text = _feature_effect_text(
            supporters,
            value_column="linear_score_contribution",
            unit=" points" if layperson else " score units",
        )
        if layperson:
            text = (
                f"The model selected {predicted_class} by giving each measurement "
                "a learned weight and combining the results. The measurements are "
                f"first put on comparable scales. {comparison} The values that "
                f"most increased support for {predicted_class} were {support_text}. "
                "These numbers describe the model's calculation; they do not show "
                "what would happen if a measurement were changed."
            )
        else:
            text = (
                f"The logistic-regression classifier selected {predicted_class} by "
                "comparing linear class scores after standardizing the inputs. "
                f"{comparison} The largest positive terms in the selected class score "
                f"are {support_text}. These are fitted linear-score contributions, "
                "not causal effects."
            )
    elif model_name == "RBF support vector machine":
        support_vectors = model.steps[-1][1].n_support_
        support_text = ", ".join(
            f"{class_label}: {int(count)}"
            for class_label, count in zip(classes, support_vectors, strict=True)
        )
        if layperson:
            text = (
                f"The model selected {predicted_class} by comparing this case with "
                "important examples learned during training and checking which side "
                f"of its learned boundaries the case falls on. {comparison} This "
                "kind of model does not provide a simple measurement-by-measurement "
                "breakdown of its decision."
            )
        else:
            text = (
                f"The RBF support-vector machine selected {predicted_class} through "
                "kernel decision functions that compare the standardized query with "
                f"fitted support vectors ({support_text}). {comparison} The displayed "
                "probabilities are a separate calibration of the SVM scores and are "
                "not a feature-additive explanation."
            )
    else:  # pragma: no cover - guarded by the gym model selector
        text = f"The fitted classifier selected {predicted_class}. {comparison}"

    return BlackBoxDecisionExplanation(
        model_name=model_name,
        predicted_class=predicted_class,
        predicted_probability=predicted_probability,
        baseline_probability=baseline_probability,
        text=text,
        class_scores=class_scores,
        feature_evidence=feature_evidence,
    )


def _explain_random_forest_decision(
    model: RandomForestClassifier,
    query: pd.DataFrame,
    *,
    predicted_class: Any,
    predicted_position: int,
    predicted_probability: float,
    class_scores: pd.DataFrame,
    audience: str = "Technical",
) -> BlackBoxDecisionExplanation:
    layperson = _layperson_audience(audience)
    classes = list(model.classes_)
    query_values = query.iloc[0].to_numpy(dtype=np.float32)
    n_features = len(query.columns)
    probability_contributions = np.zeros(n_features, dtype=float)
    trees_using_feature = np.zeros(n_features, dtype=int)
    path_splits = np.zeros(n_features, dtype=int)
    votes = {class_label: 0 for class_label in classes}
    baseline_probability = 0.0

    for estimator in model.estimators_:
        tree_probability = np.asarray(
            estimator.predict_proba(query_values.reshape(1, -1))[0],
            dtype=float,
        )
        internal_classes = np.asarray(estimator.classes_, dtype=int)
        full_tree_probability = np.zeros(len(classes), dtype=float)
        full_tree_probability[internal_classes] = tree_probability
        vote_position = int(np.argmax(full_tree_probability))
        votes[classes[vote_position]] += 1

        node = 0
        root_probability = _tree_node_probabilities(
            estimator,
            node,
            internal_classes,
            len(classes),
        )
        baseline_probability += root_probability[predicted_position]
        used_in_tree: set[int] = set()
        while estimator.tree_.feature[node] >= 0:
            feature_index = int(estimator.tree_.feature[node])
            used_in_tree.add(feature_index)
            path_splits[feature_index] += 1
            parent_probability = _tree_node_probabilities(
                estimator,
                node,
                internal_classes,
                len(classes),
            )
            if query_values[feature_index] <= estimator.tree_.threshold[node]:
                child = int(estimator.tree_.children_left[node])
            else:
                child = int(estimator.tree_.children_right[node])
            child_probability = _tree_node_probabilities(
                estimator,
                child,
                internal_classes,
                len(classes),
            )
            probability_contributions[feature_index] += (
                child_probability[predicted_position]
                - parent_probability[predicted_position]
            )
            node = child
        for feature_index in used_in_tree:
            trees_using_feature[feature_index] += 1

    tree_count = len(model.estimators_)
    baseline_probability /= tree_count
    probability_contributions /= tree_count
    class_scores = class_scores.copy()
    class_scores["tree_votes"] = class_scores["class_label"].map(votes).astype(int)
    class_scores["tree_vote_percent"] = (
        100.0 * class_scores["tree_votes"] / tree_count
    )

    feature_evidence = pd.DataFrame(
        {
            "feature": query.columns,
            "query_value": query.iloc[0].to_numpy(dtype=float),
            "probability_contribution": probability_contributions,
            "probability_point_contribution": 100.0 * probability_contributions,
            "trees_using_feature": trees_using_feature,
            "trees_using_feature_percent": 100.0 * trees_using_feature / tree_count,
            "path_splits": path_splits,
            "effect": np.where(
                probability_contributions >= 0,
                f"Supports {predicted_class}",
                f"Opposes {predicted_class}",
            ),
        }
    )
    feature_evidence["absolute_probability_contribution"] = feature_evidence[
        "probability_contribution"
    ].abs()
    feature_evidence = feature_evidence.sort_values(
        "absolute_probability_contribution",
        ascending=False,
        kind="stable",
        ignore_index=True,
    )

    runner_up = class_scores[class_scores["class_label"] != predicted_class].iloc[0]
    predicted_row = class_scores[class_scores["class_label"] == predicted_class].iloc[0]
    strongest = feature_evidence.head(min(3, len(feature_evidence)))
    effect_text = _feature_effect_text(
        strongest,
        value_column="probability_point_contribution",
        unit=" points" if layperson else " probability points",
    )
    if layperson:
        text = (
            f"The model combines {tree_count} decision trees. "
            f"{predicted_class} received the strongest combined support: "
            f"{100.0 * predicted_probability:.1f}%, compared with "
            f"{float(runner_up['probability_percent']):.1f}% for "
            f"{runner_up['class_label']}. In a simple count, "
            f"{int(predicted_row['tree_votes'])} trees favored {predicted_class} "
            f"and {int(runner_up['tree_votes'])} favored "
            f"{runner_up['class_label']}. The measurements that most moved the "
            f"combined result were {effect_text}. These numbers describe the "
            "model's calculation; they do not show that a measurement caused the "
            "result."
        )
    else:
        text = (
            f"The random forest selected {predicted_class} because it had the highest "
            f"mean leaf probability across {tree_count} trees: "
            f"{100.0 * predicted_probability:.1f}%, versus "
            f"{float(runner_up['probability_percent']):.1f}% for "
            f"{runner_up['class_label']}. At the hard-vote level, "
            f"{int(predicted_row['tree_votes'])} of {tree_count} trees selected "
            f"{predicted_class}, while {int(runner_up['tree_votes'])} selected "
            f"{runner_up['class_label']}. Relative to the trees' average root "
            f"probability of {100.0 * baseline_probability:.1f}% for "
            f"{predicted_class}, the largest path contributions were {effect_text}. "
            "The root probability plus all path contributions exactly reconstructs "
            "the forest probability; these contributions describe the fitted model's "
            "routing, not causal feature effects."
        )
    return BlackBoxDecisionExplanation(
        model_name="Random forest",
        predicted_class=predicted_class,
        predicted_probability=predicted_probability,
        baseline_probability=baseline_probability,
        text=text,
        class_scores=class_scores,
        feature_evidence=feature_evidence,
    )


def _tree_node_probabilities(
    estimator: Any,
    node: int,
    internal_classes: np.ndarray,
    class_count: int,
) -> np.ndarray:
    values = np.asarray(estimator.tree_.value[node], dtype=float).reshape(-1)
    total = float(values.sum())
    if total > 0:
        values = values / total
    full = np.zeros(class_count, dtype=float)
    full[internal_classes] = values
    return full


def _decision_scores(
    model: Any,
    query: pd.DataFrame,
    classes: list[Any],
) -> np.ndarray | None:
    if not hasattr(model, "decision_function"):
        return None
    scores = np.asarray(model.decision_function(query), dtype=float).reshape(-1)
    if len(classes) == 2 and len(scores) == 1:
        return np.asarray([-scores[0], scores[0]], dtype=float)
    if len(scores) == len(classes):
        return scores
    return None


def _feature_effect_text(
    rows: pd.DataFrame,
    *,
    value_column: str,
    unit: str,
) -> str:
    if rows.empty:
        return "no positive feature term"
    return "; ".join(
        f"{row.feature} ({getattr(row, value_column):+0.1f}{unit})"
        for row in rows.itertuples(index=False)
    )


def run_gym_experiment(
    dataset_config: SyntheticDatasetConfig,
    experiment_config: GymExperimentConfig,
) -> GymRunResult:
    """Generate, train, explain, diagnose, and time one complete experiment."""

    _validate_experiment_config(experiment_config)
    total_started = time.perf_counter()

    generation_started = time.perf_counter()
    X, y, feature_types = load_gym_dataset(dataset_config)
    generation_seconds = time.perf_counter() - generation_started
    LOGGER.info(
        "Dataset %s prepared in %.3f seconds",
        dataset_config.dataset_name,
        generation_seconds,
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        stratify=y,
        random_state=experiment_config.random_state,
    )

    training_started = time.perf_counter()
    model = build_black_box(
        experiment_config.black_box,
        random_state=experiment_config.random_state,
    )
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    accuracy = float(accuracy_score(y_test, predictions))
    training_seconds = time.perf_counter() - training_started

    explanation_started = time.perf_counter()
    explainer = GMMExplainer(
        model,
        sample_size_per_class=experiment_config.sample_size_per_class,
        max_components=experiment_config.max_components,
        random_state=experiment_config.random_state,
        importance_repeats=5,
        feature_types=feature_types,
    ).fit(
        X_train,
        X_evaluation=X_test,
        y_evaluation=y_test,
    )
    global_summary = explainer.explain_global()
    global_text = explainer.explain_global_text(
        audience=experiment_config.explanation_audience,
    )

    local: LocalExplanation | None = None
    local_text: str | None = None
    black_box_decision: BlackBoxDecisionExplanation | None = None
    lime: LimeLocalExplanation | None = None
    counterfactual: CounterfactualExplanation | None = None
    counterfactual_text: str | None = None
    contrastive: ContrastiveExplanation | None = None
    contrastive_text: str | None = None
    query_index: Any | None = None
    query: pd.DataFrame | None = None
    if experiment_config.explanation_type != "Global plain-fact":
        if experiment_config.query_position >= len(X_test):
            raise ValueError(
                "query_position exceeds the held-out set; choose a smaller value."
            )
        query = X_test.iloc[[experiment_config.query_position]]
        query_index = query.index[0]

    counterfactual_seconds = 0.0
    contrastive_seconds = 0.0
    black_box_explanation_seconds = 0.0
    if experiment_config.explanation_type == "Local plain-fact":
        assert query is not None
        local = explainer.explain_local(
            query,
            neighbors_per_class=experiment_config.neighbors_per_class,
        )
        local_text = explainer.explain_local_text(
            local,
            instance_label=query_index,
            audience=experiment_config.explanation_audience,
        )
        black_box_started = time.perf_counter()
        black_box_decision = explain_black_box_decision(
            model,
            query,
            model_name=experiment_config.black_box,
            audience=experiment_config.explanation_audience,
        )
        black_box_explanation_seconds = time.perf_counter() - black_box_started
        LOGGER.info(
            "%s decision explanation completed in %.3f seconds",
            experiment_config.black_box,
            black_box_explanation_seconds,
        )
    elif experiment_config.explanation_type == "Counterfactual":
        assert query is not None
        counterfactual_started = time.perf_counter()
        counterfactual = explainer.explain_counterfactual(
            query,
            target_class=experiment_config.foil_class,
        )
        counterfactual_text = explainer.explain_counterfactual_text(
            counterfactual,
            instance_label=query_index,
            audience=experiment_config.explanation_audience,
        )
        counterfactual_seconds = time.perf_counter() - counterfactual_started
        LOGGER.info(
            "Counterfactual explanation completed in %.3f seconds",
            counterfactual_seconds,
        )
    elif experiment_config.explanation_type == "Contrastive":
        assert query is not None
        contrastive_started = time.perf_counter()
        contrastive = explainer.explain_contrastive(
            query,
            foil_class=experiment_config.foil_class,
        )
        contrastive_text = explainer.explain_contrastive_text(
            contrastive,
            instance_label=query_index,
            audience=experiment_config.explanation_audience,
        )
        contrastive_seconds = time.perf_counter() - contrastive_started
        LOGGER.info(
            "Contrastive explanation completed in %.3f seconds",
            contrastive_seconds,
        )
    gmm_explanation_seconds = time.perf_counter() - explanation_started

    lime_explanation_seconds = 0.0
    if experiment_config.explanation_type == "Local plain-fact":
        assert query is not None
        lime_started = time.perf_counter()
        lime = explain_with_lime(
            model,
            X_train,
            query,
            feature_types,
            num_samples=experiment_config.lime_num_samples,
            random_state=experiment_config.random_state,
        )
        lime_explanation_seconds = time.perf_counter() - lime_started
        LOGGER.info(
            "LIME explained instance %s in %.3f seconds",
            query_index,
            lime_explanation_seconds,
        )
    explanation_seconds = gmm_explanation_seconds + lime_explanation_seconds

    diagnostics_started = time.perf_counter()
    domain_diagnostics, class_fidelity = _sample_diagnostics(
        explainer,
        model,
        X_train,
        feature_types,
    )
    diagnostics_seconds = time.perf_counter() - diagnostics_started
    total_seconds = time.perf_counter() - total_started
    timings = {
        "data_generation_seconds": generation_seconds,
        "black_box_training_seconds": training_seconds,
        "gmm_explanation_seconds": gmm_explanation_seconds,
        "lime_explanation_seconds": lime_explanation_seconds,
        "counterfactual_seconds": counterfactual_seconds,
        "contrastive_seconds": contrastive_seconds,
        "black_box_explanation_seconds": black_box_explanation_seconds,
        "explanation_seconds": explanation_seconds,
        "diagnostics_seconds": diagnostics_seconds,
        "total_experiment_seconds": total_seconds,
    }
    LOGGER.info(
        "GMM-XAI gym experiment completed in %.3f seconds",
        total_seconds,
    )

    return GymRunResult(
        dataset_config=dataset_config,
        experiment_config=experiment_config,
        X=X,
        y=y,
        feature_types=feature_types,
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        model=model,
        explainer=explainer,
        accuracy=accuracy,
        global_summary=global_summary,
        global_text=global_text,
        local=local,
        local_text=local_text,
        black_box_decision=black_box_decision,
        lime=lime,
        counterfactual=counterfactual,
        counterfactual_text=counterfactual_text,
        contrastive=contrastive,
        contrastive_text=contrastive_text,
        query_index=query_index,
        domain_diagnostics=domain_diagnostics,
        class_fidelity=class_fidelity,
        timings=timings,
    )


def explain_with_lime(
    model: Any,
    X_background: pd.DataFrame,
    query: pd.DataFrame,
    feature_types: dict[str, str],
    *,
    num_samples: int,
    random_state: int,
) -> LimeLocalExplanation:
    """Explain one query with LIME against the same black-box output."""

    try:
        from lime.lime_tabular import LimeTabularExplainer
    except ImportError as exc:  # pragma: no cover - guarded by the gym extra
        raise RuntimeError(
            'The LIME baseline requires the gym extra: pip install -e ".[gym]"'
        ) from exc

    if not hasattr(model, "predict_proba"):
        raise TypeError("The LIME comparison requires model.predict_proba.")
    if len(query) != 1:
        raise ValueError("LIME requires exactly one query row.")
    if list(query.columns) != list(X_background.columns):
        raise ValueError("The LIME query columns must match the background columns.")

    feature_names = list(X_background.columns)
    classes = list(model.classes_)
    predicted_class = model.predict(query)[0]
    try:
        class_position = classes.index(predicted_class)
    except ValueError as exc:
        raise RuntimeError(
            "The black-box prediction is absent from its probability classes."
        ) from exc

    categorical_features = [
        position
        for position, feature in enumerate(feature_names)
        if feature_types[feature] == "binary"
    ]
    categorical_names = {
        position: ["0", "1"] for position in categorical_features
    }
    lime_explainer = LimeTabularExplainer(
        X_background.to_numpy(dtype=float),
        mode="classification",
        feature_names=feature_names,
        class_names=[str(class_label) for class_label in classes],
        categorical_features=categorical_features,
        categorical_names=categorical_names,
        discretize_continuous=True,
        random_state=random_state,
    )

    def predict_probabilities(values: np.ndarray) -> np.ndarray:
        frame = pd.DataFrame(values, columns=feature_names)
        return np.asarray(model.predict_proba(frame), dtype=float)

    query_values = query.iloc[0].to_numpy(dtype=float)
    explanation = lime_explainer.explain_instance(
        query_values,
        predict_probabilities,
        labels=(class_position,),
        num_features=len(feature_names),
        num_samples=num_samples,
    )
    contribution_rows = [
        {
            "feature_condition": condition,
            "weight": float(weight),
            "absolute_weight": abs(float(weight)),
            "effect": (
                f"Supports {predicted_class}"
                if weight >= 0
                else f"Opposes {predicted_class}"
            ),
        }
        for condition, weight in explanation.as_list(label=class_position)
    ]
    contributions = pd.DataFrame(contribution_rows).sort_values(
        "absolute_weight",
        ascending=False,
        kind="stable",
        ignore_index=True,
    )
    probability = float(model.predict_proba(query)[0, class_position])
    local_prediction = float(np.asarray(explanation.local_pred).reshape(-1)[0])

    return LimeLocalExplanation(
        query=query.iloc[0].copy(),
        predicted_class=predicted_class,
        predicted_probability=probability,
        surrogate_prediction=local_prediction,
        surrogate_score=float(explanation.score),
        intercept=float(explanation.intercept[class_position]),
        contributions=contributions,
    )


def _sample_diagnostics(
    explainer: GMMExplainer,
    model: Any,
    X_background: pd.DataFrame,
    feature_types: dict[str, str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    normalized = explainer.samples_normalized_[explainer.feature_names_]
    samples = pd.DataFrame(
        explainer.scaler_.inverse_transform(normalized),
        columns=explainer.feature_names_,
    )
    minima = X_background.min()
    maxima = X_background.max()
    rows = []
    for feature in explainer.feature_names_:
        values = samples[feature].to_numpy(dtype=float)
        outside = (values < minima[feature]) | (values > maxima[feature])
        feature_type = feature_types[feature]
        if feature_type == "integer":
            invalid_type = ~np.isclose(values, np.rint(values), atol=1e-8)
        elif feature_type == "binary":
            invalid_type = ~(
                np.isclose(values, 0.0, atol=1e-8)
                | np.isclose(values, 1.0, atol=1e-8)
            )
        else:
            invalid_type = np.zeros(len(values), dtype=bool)
        rows.append(
            {
                "feature": feature,
                "declared_type": feature_type,
                "generated_samples": len(values),
                "outside_observed_range": int(outside.sum()),
                "outside_observed_range_percent": float(100.0 * outside.mean()),
                "invalid_declared_type": int(invalid_type.sum()),
                "invalid_declared_type_percent": float(
                    100.0 * invalid_type.mean()
                ),
            }
        )

    predicted = np.asarray(model.predict(samples))
    source_ids = explainer.samples_normalized_["class_id"].astype(int).to_numpy()
    source_labels = np.asarray(
        [explainer.id_to_class_[class_id] for class_id in source_ids],
        dtype=object,
    )
    fidelity_rows = []
    for class_label in explainer.classes_:
        mask = source_labels == class_label
        fidelity_rows.append(
            {
                "source_gmm_class": class_label,
                "generated_samples": int(mask.sum()),
                "black_box_same_class": int((predicted[mask] == class_label).sum()),
                "black_box_same_class_percent": float(
                    100.0 * np.mean(predicted[mask] == class_label)
                ),
            }
        )
    return pd.DataFrame(rows), pd.DataFrame(fidelity_rows)


def _validate_dataset_config(config: SyntheticDatasetConfig) -> None:
    if config.dataset_name not in DATASET_NAMES:
        raise ValueError(f"dataset_name must be one of {DATASET_NAMES}.")
    if config.dataset_name != "Synthetic":
        return
    if config.n_samples < 100:
        raise ValueError("n_samples must be at least 100.")
    if config.n_features < 2:
        raise ValueError("Choose at least two features in total.")
    if min(
        config.continuous_features,
        config.integer_features,
        config.binary_features,
    ) < 0:
        raise ValueError("Feature counts cannot be negative.")
    if not 2 <= config.n_classes <= 4:
        raise ValueError("n_classes must be between 2 and 4.")
    if config.class_separation <= 0:
        raise ValueError("class_separation must be positive.")
    if not 0.0 <= config.label_noise <= 0.25:
        raise ValueError("label_noise must be between 0 and 0.25.")


def _validate_experiment_config(config: GymExperimentConfig) -> None:
    if config.black_box not in BLACK_BOXES:
        raise ValueError(f"black_box must be one of {BLACK_BOXES}.")
    if config.explanation_type not in EXPLANATION_TYPES:
        raise ValueError(f"explanation_type must be one of {EXPLANATION_TYPES}.")
    _layperson_audience(config.explanation_audience)
    if config.sample_size_per_class < 10:
        raise ValueError("sample_size_per_class must be at least 10.")
    if config.max_components < 1:
        raise ValueError("max_components must be positive.")
    if config.neighbors_per_class < 1:
        raise ValueError("neighbors_per_class must be positive.")
    if config.lime_num_samples < 100:
        raise ValueError("lime_num_samples must be at least 100.")
    if config.query_position < 0:
        raise ValueError("query_position cannot be negative.")
    if config.foil_class is not None and (
        not isinstance(config.foil_class, str) or not config.foil_class.strip()
    ):
        raise ValueError("foil_class must be a non-empty class label or None.")
