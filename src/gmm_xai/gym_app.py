"""Streamlit interface for the local GMM-XAI research gym."""

from __future__ import annotations

from dataclasses import asdict
from html import escape
from io import BytesIO
import json
import logging
import math
from pathlib import Path
import sys
from typing import Any

import matplotlib

# Streamlit executes the application on a worker thread. The native macOS
# Matplotlib backend tries to create an NSWindow there and terminates the whole
# process, so the gym must select a non-GUI renderer before pyplot or the
# explainer module is imported.
matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
import pandas as pd

from gmm_xai.research_gym import (
    BLACK_BOXES,
    DATASET_DESCRIPTIONS,
    DATASET_NAMES,
    DATASET_SIZES,
    EXPLANATION_AUDIENCES,
    EXPLANATION_TYPES,
    GymExperimentConfig,
    GymRunResult,
    SyntheticDatasetConfig,
    class_labels_for_dataset,
    prepare_uploaded_dataset,
    run_gym_experiment,
)
from gmm_xai.ui_theme import apply_visual_theme, sidebar_section


LOGGER = logging.getLogger(__name__)
_UPLOAD_OPTION = "Upload CSV"


def render_app() -> None:
    """Render the complete local research interface."""

    try:
        import streamlit as st
    except ImportError as exc:  # pragma: no cover - exercised by the launcher
        raise RuntimeError(
            'The research gym requires Streamlit. Install it with: pip install -e ".[gym]"'
        ) from exc

    st.set_page_config(
        page_title="GMM-XAI | Explanation Workbench",
        page_icon="◈",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    apply_visual_theme(st)
    st.markdown(
        '<div class="gx-eyebrow">GMM-XAI · Explanation workbench</div>',
        unsafe_allow_html=True,
    )
    st.title("Explain the black box through class patterns.")
    st.markdown(
        """
        <p class="gx-lede">
        Fit class-conditional Gaussian mixture profiles, inspect how the model
        represents each predicted class, and relate an individual query to those
        patterns through one coherent explanation geometry.
        </p>
        """,
        unsafe_allow_html=True,
    )

    dataset_override: tuple[pd.DataFrame, pd.Series, dict[str, str]] | None = None
    upload_error: str | None = None
    uploaded_labels: tuple[str, ...] | None = None

    with st.sidebar:
        st.markdown(
            """
            <div class="gx-side-brand">
              <strong>GMM-XAI</strong>
              <span>Configure one reproducible explanation run</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        sidebar_section(st, "01", "Data source")
        dataset_name = st.selectbox("Source", DATASET_NAMES + (_UPLOAD_OPTION,))
        if dataset_name == "Synthetic":
            with st.expander("Synthetic data design", expanded=True):
                n_samples = st.slider("Observations", 200, 5_000, 500, step=100)
                n_classes = st.slider("Classes", 2, 4, 2)
                continuous_features = st.number_input(
                    "Continuous variables", min_value=0, max_value=20, value=4, step=1
                )
                integer_features = st.number_input(
                    "Integer variables", min_value=0, max_value=20, value=2, step=1
                )
                binary_features = st.number_input(
                    "Binary variables", min_value=0, max_value=20, value=1, step=1
                )
                class_separation = st.slider(
                    "Class separation", 0.3, 3.0, 1.5, step=0.1
                )
                label_noise = st.slider(
                    "Label noise", 0.0, 0.25, 0.03, step=0.01
                )
                st.caption(
                    "The local builder is numeric/binary. The paper's mixed-data "
                    "experiments use the native Gaussian–categorical backend."
                )
        elif dataset_name == _UPLOAD_OPTION:
            uploaded_file = st.file_uploader(
                "CSV file",
                type=["csv"],
                help="The file stays in this local Streamlit session.",
            )
            n_samples = 40
            n_classes = 2
            continuous_features = 0
            integer_features = 0
            binary_features = 0
            class_separation = 1.5
            label_noise = 0.0
            if uploaded_file is not None:
                try:
                    uploaded_file.seek(0)
                    uploaded_frame = pd.read_csv(uploaded_file)
                    if uploaded_frame.empty or not len(uploaded_frame.columns):
                        raise ValueError("The uploaded CSV is empty.")
                    target_column = st.selectbox(
                        "Target column",
                        list(uploaded_frame.columns),
                        index=len(uploaded_frame.columns) - 1,
                    )
                    dataset_override = prepare_uploaded_dataset(
                        uploaded_frame,
                        target_column=str(target_column),
                    )
                    upload_X, upload_y, upload_types = dataset_override
                    n_samples = len(upload_X)
                    n_classes = int(upload_y.nunique())
                    continuous_features = sum(
                        value == "continuous" for value in upload_types.values()
                    )
                    integer_features = sum(
                        value == "integer" for value in upload_types.values()
                    )
                    binary_features = sum(
                        value == "binary" for value in upload_types.values()
                    )
                    uploaded_labels = tuple(sorted(upload_y.unique().tolist()))
                    st.markdown(
                        (
                            '<div class="gx-upload-ok">'
                            f'{n_samples:,} rows · {upload_X.shape[1]} predictors · '
                            f'{n_classes} classes</div>'
                        ),
                        unsafe_allow_html=True,
                    )
                    st.caption(
                        "Numeric predictors are detected as continuous, integer, "
                        "or binary. Non-numeric predictors are rejected rather than "
                        "silently encoded."
                    )
                except Exception as exc:
                    upload_error = str(exc)
                    st.error(upload_error)
            else:
                st.caption(
                    "Upload a CSV with one target column and 2–50 numeric predictors."
                )
        else:
            n_samples = DATASET_SIZES[str(dataset_name)]
            n_classes = len(
                class_labels_for_dataset(str(dataset_name), synthetic_classes=2)
            )
            continuous_features = 4
            integer_features = 2
            binary_features = 1
            class_separation = 1.5
            label_noise = 0.0
            st.caption(DATASET_DESCRIPTIONS[str(dataset_name)])
            if dataset_name == "Titanic (OpenML)":
                st.caption(
                    "Higher-cardinality fields are omitted in this compact local demo."
                )

        sidebar_section(st, "02", "Black-box model")
        black_box = st.selectbox("Classifier", BLACK_BOXES)

        sidebar_section(st, "03", "Explanation")
        explanation_type = st.selectbox("Type", EXPLANATION_TYPES)
        explanation_audience = st.selectbox(
            "Audience",
            EXPLANATION_AUDIENCES,
            help=(
                "Technical keeps research terminology and full evidence tables. "
                "Layperson uses plain language and simplified labels."
            ),
        )
        st.caption(
            "Plain language with simplified labels; diagnostics remain technical."
            if explanation_audience == "Layperson"
            else "Full terminology, evidence tables, and diagnostics."
        )
        neighbors = 40
        query_position = 0
        foil_class = None
        if explanation_type != "Global plain-fact":
            st.markdown("**Query**")
            query_position = st.slider(
                "Held-out query position",
                0,
                max(0, math.ceil(int(n_samples) * 0.25) - 1),
                0,
            )
        if explanation_type in {"Counterfactual", "Contrastive"}:
            class_choice_label = (
                "Target class (Q)"
                if explanation_type == "Counterfactual"
                else "Foil class (Q)"
            )
            if uploaded_labels is not None:
                available_labels = uploaded_labels
            elif dataset_name == _UPLOAD_OPTION:
                available_labels = tuple()
            else:
                available_labels = class_labels_for_dataset(
                    str(dataset_name),
                    synthetic_classes=int(n_classes),
                )
            foil_choice = st.selectbox(
                class_choice_label,
                ["Closest alternative"] + list(available_labels),
            )
            if foil_choice != "Closest alternative":
                foil_class = str(foil_choice)

        with st.expander("Advanced run settings"):
            sample_size = st.slider(
                "GMM samples per class", 50, 2_000, 500, step=50
            )
            max_components = st.slider("Maximum GMM components", 1, 20, 6)
            if explanation_type == "Local plain-fact":
                neighbors = st.slider(
                    "Diagnostic neighbors per class", 5, 200, 40, step=5
                )
            seed = st.number_input(
                "Random seed", min_value=0, max_value=1_000_000, value=42, step=1
            )
        run_clicked = st.button(
            "Generate explanation",
            type="primary",
            width="stretch",
            disabled=(
                dataset_name == _UPLOAD_OPTION
                and (dataset_override is None or upload_error is not None)
            ),
        )

    if run_clicked:
        dataset_config = SyntheticDatasetConfig(
            dataset_name=str(dataset_name),
            n_samples=int(n_samples),
            continuous_features=int(continuous_features),
            integer_features=int(integer_features),
            binary_features=int(binary_features),
            n_classes=int(n_classes),
            class_separation=float(class_separation),
            label_noise=float(label_noise),
            random_state=int(seed),
        )
        experiment_config = GymExperimentConfig(
            black_box=str(black_box),
            explanation_type=str(explanation_type),
            explanation_audience=str(explanation_audience),
            sample_size_per_class=int(sample_size),
            max_components=int(max_components),
            neighbors_per_class=int(neighbors),
            query_position=int(query_position),
            foil_class=foil_class,
            random_state=int(seed),
        )
        try:
            with st.spinner("Fitting the black box and building class profiles…"):
                st.session_state["gym_result"] = run_gym_experiment(
                    dataset_config,
                    experiment_config,
                    dataset_override=dataset_override,
                )
        except Exception as exc:  # Streamlit must keep the session alive for feedback.
            LOGGER.exception("GMM-XAI gym run failed")
            st.error(f"The experiment could not complete: {exc}")

    result: GymRunResult | None = st.session_state.get("gym_result")
    if result is not None and (
        not hasattr(result, "black_box_decision")
        or not hasattr(result.experiment_config, "explanation_audience")
    ):
        st.session_state.pop("gym_result", None)
        result = None
        st.info(
            "The gym was updated with new explanation controls. Run the "
            "experiment again to refresh the result."
        )
    if result is None:
        _render_empty_state(st)
        return

    _render_result(st, result)


def _render_empty_state(st: Any) -> None:
    st.markdown(
        """
        <section class="gx-welcome">
          <div class="gx-welcome-head">
            <strong>Four questions, one shared representation</strong>
            <span>Choose an explanation mode in the control panel</span>
          </div>
          <div class="gx-card-grid">
            <article class="gx-mode-card">
              <small>GLOBAL</small>
              <b>How does the model represent each class?</b>
              <p>Inspect class-level GMM profiles induced by black-box predictions.</p>
            </article>
            <article class="gx-mode-card">
              <small>LOCAL</small>
              <b>Why was this instance predicted this way?</b>
              <p>Compare the query with the model's class patterns using the same geometry.</p>
            </article>
            <article class="gx-mode-card">
              <small>CONTRASTIVE</small>
              <b>Why this class rather than another?</b>
              <p>Show which features make the query resemble the fact more than the foil.</p>
            </article>
            <article class="gx-mode-card">
              <small>COUNTERFACTUAL</small>
              <b>What nearby case changes the result?</b>
              <p>Search a target-class GMM for a valid nearby alternative observation.</p>
            </article>
          </div>
        </section>
        <div class="gx-workflow">
          <div><b>01</b><span>Choose data and model</span></div>
          <div><b>02</b><span>Generate class profiles</span></div>
          <div><b>03</b><span>Inspect and export evidence</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_result(st: Any, result: GymRunResult) -> None:
    layperson = _is_layperson(result)
    st.markdown(
        (
            '<div class="gx-result-heading">'
            f'<strong>{escape(result.experiment_config.explanation_type)}</strong>'
            f'<span>{escape(result.dataset_config.dataset_name)} · '
            f'{escape(result.experiment_config.black_box)} · '
            f'seed {result.experiment_config.random_state}</span>'
            '</div>'
        ),
        unsafe_allow_html=True,
    )
    metric_columns = st.columns(4)
    metric_columns[0].metric(
        "Test accuracy" if layperson else "Held-out accuracy",
        f"{100 * result.accuracy:.1f}%",
    )
    metric_columns[1].metric("Observations", f"{len(result.X):,}")
    metric_columns[2].metric("Features", result.X.shape[1])
    metric_columns[3].metric(
        "Total runtime",
        f"{result.timings['total_experiment_seconds']:.2f} s",
    )

    explanation_tab, diagnostics_tab, data_tab = st.tabs(
        ["Explanation", "Model diagnostics", "Data"]
    )

    with explanation_tab:
        explanation_type = result.experiment_config.explanation_type
        if explanation_type == "Local plain-fact":
            _render_local(st, result)
        elif explanation_type == "Global plain-fact":
            _render_global(st, result)
        elif explanation_type == "Counterfactual":
            _render_counterfactual(st, result)
        else:
            _render_contrastive(st, result)

    with diagnostics_tab:
        _render_diagnostics(st, result)

    with data_tab:
        preview = result.X.copy()
        preview["target"] = result.y
        st.subheader(f"Dataset preview · {result.dataset_config.dataset_name}")
        st.dataframe(preview.head(100), hide_index=False, width="stretch")
        st.download_button(
            "Download dataset",
            preview.to_csv(index=False).encode("utf-8"),
            file_name="gmm_xai_dataset.csv",
            mime="text/csv",
        )
        st.subheader("Class balance")
        st.dataframe(
            result.y.value_counts().rename("observations").to_frame(),
            width="stretch",
        )
        st.subheader("Feature declarations")
        st.dataframe(
            [
                {"feature": feature, "declared_type": feature_type}
                for feature, feature_type in result.feature_types.items()
            ],
            hide_index=True,
            width="stretch",
        )


def _render_local(st: Any, result: GymRunResult) -> None:
    if (
        result.local is None
        or result.local_text is None
        or result.black_box_decision is None
    ):
        st.error("The local explanation is missing from this run.")
        return
    layperson = _is_layperson(result)
    if layperson:
        st.subheader(f"Explanation for case {result.query_index}")
        st.caption(
            f"GMM-XAI explains why the model returned "
            f"**{result.local.predicted_class}** for this case."
        )
        st.markdown("#### Pattern-based explanation")
    else:
        st.subheader(f"Local GMM-XAI explanation · instance {result.query_index}")
        st.caption(
            f"GMM-XAI relates the black-box output "
            f"**{result.local.predicted_class}** for this exact held-out instance."
        )
        st.markdown("#### GMM-XAI plain-fact")
    figure, _ = result.explainer.plot_local(
        result.local,
        audience=_audience(result),
    )
    image = _figure_bytes(figure)
    st.pyplot(figure, width="stretch")
    plt.close(figure)

    decision = result.black_box_decision
    st.markdown(
        "#### How the model reached this result"
        if layperson
        else "#### How the black box reached this output"
    )
    st.markdown(decision.text)
    detail_columns = st.columns([1, 2])
    with detail_columns[0]:
        st.markdown("**Result support**" if layperson else "**Class scores**")
        score_table = decision.class_scores
        if layperson:
            score_columns = ["class_label", "probability_percent"]
            if "tree_votes" in score_table:
                score_columns.append("tree_votes")
            score_table = score_table[score_columns].rename(
                columns={
                    "class_label": "Result",
                    "probability_percent": "Support (%)",
                    "tree_votes": "Trees favoring result",
                }
            )
        st.dataframe(score_table, hide_index=True, width="stretch")
    if not decision.feature_evidence.empty:
        with detail_columns[1]:
            if layperson:
                evidence_title = "Measurements that influenced the result"
                evidence_columns = [
                    column
                    for column in (
                        "feature",
                        "query_value",
                        "probability_point_contribution",
                        "linear_score_contribution",
                        "trees_using_feature_percent",
                        "effect",
                    )
                    if column in decision.feature_evidence
                ]
                evidence_table = decision.feature_evidence[evidence_columns].rename(
                    columns={
                        "feature": "Measurement",
                        "query_value": "Value",
                        "probability_point_contribution": "Effect on result (points)",
                        "linear_score_contribution": "Effect on result",
                        "trees_using_feature_percent": "Trees using measurement (%)",
                        "effect": "Direction",
                    }
                )
            else:
                evidence_title = (
                    "Random-forest path contributions"
                    if decision.model_name == "Random forest"
                    else "Model-specific feature evidence"
                )
                evidence_table = decision.feature_evidence
            st.markdown(f"**{evidence_title}**")
            st.dataframe(
                evidence_table,
                hide_index=True,
                width="stretch",
            )

    st.markdown(
        "#### How this case compares with typical patterns"
        if layperson
        else "#### GMM-XAI profile interpretation"
    )
    st.markdown(result.local_text)
    combined_text = decision.text + "\n\n" + result.local_text

    downloads = st.columns(3)
    downloads[0].download_button(
        "Download plot",
        image,
        file_name="local_plain_fact.png",
        mime="image/png",
    )
    downloads[1].download_button(
        "Download text",
        combined_text.encode("utf-8"),
        file_name="local_plain_fact.txt",
        mime="text/plain",
    )
    downloads[2].download_button(
        "Download distances",
        result.local.distances.to_csv(index=False).encode("utf-8"),
        file_name="local_distances.csv",
        mime="text/csv",
    )

    if layperson:
        st.subheader("Match with each typical result")
        st.caption(
            "These percentages measure resemblance to the solid lines in the "
            "plot. They are not the model's confidence scores."
        )
        similarity_table = result.local.distances[
            ["class_label", "similarity_percent"]
        ].rename(
            columns={
                "class_label": "Result",
                "similarity_percent": "Match (%)",
            }
        )
    else:
        st.subheader("Class similarities · global median reference")
        st.caption(
            "Similarity uses the same solid class-median profiles shown in the "
            "plot. Mean neighbor distance is retained only as a diagnostic."
        )
        similarity_table = result.local.distances
    st.dataframe(similarity_table, hide_index=True, width="stretch")

def _render_counterfactual(st: Any, result: GymRunResult) -> None:
    explanation = result.counterfactual
    text = result.counterfactual_text
    if explanation is None or text is None:
        st.error("The counterfactual explanation is missing from this run.")
        return

    layperson = _is_layperson(result)
    if layperson:
        st.subheader(
            f"Nearby example that changes the model result · case "
            f"{result.query_index} · {explanation.factual_class} → "
            f"{explanation.target_class}"
        )
        st.caption(
            "The system searches for a nearby example that makes the same model "
            "return the requested alternative result."
        )
    else:
        st.subheader(
            f"Counterfactual explanation · instance {result.query_index} · "
            f"{explanation.factual_class} → {explanation.target_class}"
        )
        st.caption(
            "The selected candidate comes from the target-class GMM, is repaired "
            "to the observed numeric domain, and is accepted only if the same "
            "black box predicts the requested target class."
        )
    figure, _ = result.explainer.plot_counterfactual(
        explanation,
        audience=_audience(result),
    )
    image = _figure_bytes(figure)
    st.pyplot(figure, width="stretch")
    plt.close(figure)
    st.markdown(text)

    metrics = st.columns(4)
    metrics[0].metric(
        "New result" if layperson else "Target class",
        str(explanation.target_class),
    )
    metrics[1].metric(
        "Values changed" if layperson else "Changed features",
        explanation.changed_features,
    )
    metrics[2].metric(
        "Amount of change" if layperson else "Weighted distance",
        f"{explanation.weighted_distance:.3f}",
    )
    probability = (
        "n/a"
        if explanation.target_probability is None
        else f"{100.0 * explanation.target_probability:.1f}%"
    )
    metrics[3].metric(
        "Model support" if layperson else "Target probability",
        probability,
    )

    changed = explanation.changes[explanation.changes["changed"]].copy()
    downloads = st.columns(3)
    downloads[0].download_button(
        "Download counterfactual plot",
        image,
        file_name="counterfactual_explanation.png",
        mime="image/png",
    )
    downloads[1].download_button(
        "Download counterfactual text",
        text.encode("utf-8"),
        file_name="counterfactual_explanation.txt",
        mime="text/plain",
    )
    downloads[2].download_button(
        "Download feature changes",
        changed.to_csv(index=False).encode("utf-8"),
        file_name="counterfactual_changes.csv",
        mime="text/csv",
    )
    st.subheader(
        "Measurements changed"
        if layperson
        else "Counterfactual feature changes"
    )
    change_columns = [
        "feature",
        "factual_value",
        "counterfactual_value",
        "change",
        "direction",
    ]
    if not layperson:
        change_columns.insert(1, "feature_type")
    change_table = changed[change_columns]
    if layperson:
        change_table = change_table.rename(
            columns={
                "feature": "Measurement",
                "factual_value": "Current value",
                "counterfactual_value": "New value",
                "change": "Difference",
                "direction": "Direction",
            }
        )
    st.dataframe(
        change_table,
        hide_index=True,
        width="stretch",
    )
    if layperson:
        st.caption(
            f"The search checked {explanation.candidate_count:,} generated "
            f"examples and found {explanation.valid_candidate_count:,} that "
            "produced the requested result. This is not advice or proof that the "
            "changes are possible in real life."
        )
    else:
        st.caption(
            f"Finite search: {explanation.valid_candidate_count:,} valid target "
            f"candidates among {explanation.candidate_count:,} generated candidates. "
            "This result is not a causal or actionable recommendation."
        )


def _render_contrastive(st: Any, result: GymRunResult) -> None:
    explanation = result.contrastive
    text = result.contrastive_text
    if explanation is None or text is None:
        st.error("The contrastive explanation is missing from this run.")
        return

    layperson = _is_layperson(result)
    if layperson:
        st.subheader(
            f"Why {explanation.fact_class} instead of "
            f"{explanation.foil_class}? · case {result.query_index}"
        )
        st.caption(
            "The case is compared with the usual measurement patterns for the "
            "model's chosen result and the alternative result."
        )
    else:
        st.subheader(
            f"Contrastive explanation · instance {result.query_index} · why "
            f"{explanation.fact_class} rather than {explanation.foil_class}?"
        )
        st.caption(
            "The fact and foil are compared using their global GMM median profiles "
            "and the same feature weights used by the plain-fact explanation."
        )
    figure, _ = result.explainer.plot_contrastive(
        explanation,
        audience=_audience(result),
    )
    image = _figure_bytes(figure)
    st.pyplot(figure, width="stretch")
    plt.close(figure)
    st.markdown(text)

    gap = (
        explanation.fact_similarity_percent
        - explanation.foil_similarity_percent
    )
    metrics = st.columns(3)
    metrics[0].metric(
        f"{explanation.fact_class} match"
        if layperson
        else f"{explanation.fact_class} similarity",
        f"{explanation.fact_similarity_percent:.1f}%",
    )
    metrics[1].metric(
        f"{explanation.foil_class} match"
        if layperson
        else f"{explanation.foil_class} similarity",
        f"{explanation.foil_similarity_percent:.1f}%",
    )
    metrics[2].metric(
        "Difference in match" if layperson else "Fact–foil gap",
        f"{gap:+.1f} points",
    )

    evidence_columns = [
        "feature",
        "query_value",
        "fact_median",
        "foil_median",
        "contrastive_advantage",
        "effect",
    ]
    downloads = st.columns(3)
    downloads[0].download_button(
        "Download contrastive plot",
        image,
        file_name="contrastive_explanation.png",
        mime="image/png",
    )
    downloads[1].download_button(
        "Download contrastive text",
        text.encode("utf-8"),
        file_name="contrastive_explanation.txt",
        mime="text/plain",
    )
    downloads[2].download_button(
        "Download contrastive evidence",
        explanation.differences.to_csv(index=False).encode("utf-8"),
        file_name="contrastive_evidence.csv",
        mime="text/csv",
    )
    st.subheader(
        "Measurements favoring one result"
        if layperson
        else "Contrastive feature evidence"
    )
    evidence_table = explanation.differences[evidence_columns]
    if layperson:
        evidence_table = evidence_table.rename(
            columns={
                "feature": "Measurement",
                "query_value": "Current value",
                "fact_median": f"Usual {explanation.fact_class} value",
                "foil_median": f"Usual {explanation.foil_class} value",
                "contrastive_advantage": "Evidence for chosen result",
                "effect": "Direction",
            }
        )
    st.dataframe(
        evidence_table,
        hide_index=True,
        width="stretch",
    )
    if layperson:
        st.caption(
            "A positive number means the measurement looks more like the chosen "
            "result than the alternative. It does not prove that changing the "
            "measurement would change the model's result."
        )
    else:
        st.caption(
            "Positive contrastive advantage means the feature places the query "
            "closer to the fact profile than to the foil profile. This is "
            "associative profile evidence, not a causal claim."
        )


def _render_global(st: Any, result: GymRunResult) -> None:
    layperson = _is_layperson(result)
    st.subheader(
        "Overall patterns behind the model's results"
        if layperson
        else "Global plain-fact explanation"
    )
    figure, _ = result.explainer.plot_global(
        audience=_audience(result),
    )
    image = _figure_bytes(figure)
    st.pyplot(figure, width="stretch")
    plt.close(figure)
    st.markdown(result.global_text)

    downloads = st.columns(3)
    downloads[0].download_button(
        "Download plot",
        image,
        file_name="global_plain_fact.png",
        mime="image/png",
    )
    downloads[1].download_button(
        "Download text",
        result.global_text.encode("utf-8"),
        file_name="global_plain_fact.txt",
        mime="text/plain",
    )
    downloads[2].download_button(
        "Download summary",
        result.global_summary.to_csv(index=False).encode("utf-8"),
        file_name="global_summary.csv",
        mime="text/csv",
    )
    if layperson:
        st.subheader("Typical measurement ranges")
        summary_table = result.global_summary[
            ["class_label", "feature", "lower", "median", "upper"]
        ].rename(
            columns={
                "class_label": "Result",
                "feature": "Measurement",
                "lower": "Typical low",
                "median": "Typical value",
                "upper": "Typical high",
            }
        )
    else:
        st.subheader("Global summary table")
        summary_table = result.global_summary
    st.dataframe(summary_table, hide_index=True, width="stretch")


def _is_layperson(result: GymRunResult) -> bool:
    return _audience(result) == "Layperson"


def _audience(result: GymRunResult) -> str:
    """Read the audience safely from results created before this control existed."""

    return getattr(result.experiment_config, "explanation_audience", "Technical")


def _render_diagnostics(st: Any, result: GymRunResult) -> None:
    st.subheader("Source-GMM agreement with black-box outputs")
    st.caption(
        "This is fidelity to the black box, not correctness against ground truth."
    )
    st.dataframe(result.class_fidelity, hide_index=True, width="stretch")
    if (result.class_fidelity["black_box_same_class_percent"] < 100.0).any():
        st.warning(
            "Some generated samples receive a different output when passed back "
            "through the black box. The table exposes this behavior; the gym does "
            "not silently relabel or discard samples."
        )

    st.subheader("Declared-domain checks")
    st.dataframe(result.domain_diagnostics, hide_index=True, width="stretch")
    if (
        (result.domain_diagnostics["outside_observed_range"] > 0).any()
        or (result.domain_diagnostics["invalid_declared_type"] > 0).any()
    ):
        st.warning(
            "The Gaussian sampler produced values outside an observed range or "
            "incompatible with a declared integer/binary type. These are reported "
            "without clipping so future validity strategies can be evaluated."
        )

    st.subheader("mclust model selection")
    st.dataframe(result.explainer.model_selection_, hide_index=True, width="stretch")
    st.subheader("Execution times")
    st.dataframe(
        [
            {"stage": stage, "seconds": seconds}
            for stage, seconds in result.timings.items()
        ],
        hide_index=True,
        width="stretch",
    )
    st.download_button(
        "Download run metadata",
        _metadata_json(result).encode("utf-8"),
        file_name="gym_run_metadata.json",
        mime="application/json",
    )


def _figure_bytes(figure: plt.Figure) -> bytes:
    buffer = BytesIO()
    figure.savefig(buffer, format="png", dpi=180, facecolor="white")
    return buffer.getvalue()


def _metadata_json(result: GymRunResult) -> str:
    metadata = {
        "dataset": asdict(result.dataset_config),
        "experiment": asdict(result.experiment_config),
        "accuracy": result.accuracy,
        "query_index": None if result.query_index is None else str(result.query_index),
        "feature_types": result.feature_types,
        "black_box_decision": (
            None
            if result.black_box_decision is None
            else {
                "model_name": result.black_box_decision.model_name,
                "predicted_class": str(
                    result.black_box_decision.predicted_class
                ),
                "predicted_probability": (
                    result.black_box_decision.predicted_probability
                ),
                "baseline_probability": (
                    result.black_box_decision.baseline_probability
                ),
            }
        ),
        "counterfactual": (
            None
            if result.counterfactual is None
            else {
                "factual_class": str(result.counterfactual.factual_class),
                "target_class": str(result.counterfactual.target_class),
                "target_probability": result.counterfactual.target_probability,
                "weighted_distance": result.counterfactual.weighted_distance,
                "changed_features": result.counterfactual.changed_features,
                "candidate_count": result.counterfactual.candidate_count,
                "valid_candidate_count": (
                    result.counterfactual.valid_candidate_count
                ),
            }
        ),
        "contrastive": (
            None
            if result.contrastive is None
            else {
                "fact_class": str(result.contrastive.fact_class),
                "foil_class": str(result.contrastive.foil_class),
                "fact_similarity_percent": (
                    result.contrastive.fact_similarity_percent
                ),
                "foil_similarity_percent": (
                    result.contrastive.foil_similarity_percent
                ),
            }
        ),
        "timings": result.timings,
    }
    return json.dumps(metadata, indent=2, sort_keys=True) + "\n"


def main() -> int:
    """Launch this module through Streamlit's local web server."""

    try:
        from streamlit.web import cli as streamlit_cli
    except ImportError as exc:
        raise SystemExit(
            'The research gym requires Streamlit. Install it with: pip install -e ".[gym]"'
        ) from exc

    script = Path(__file__).resolve()
    options = list(sys.argv[1:])
    if not any(option.startswith("--server.address") for option in options):
        options.extend(["--server.address", "127.0.0.1"])
    if not any(
        option.startswith("--browser.gatherUsageStats") for option in options
    ):
        options.extend(["--browser.gatherUsageStats", "false"])
    sys.argv = ["streamlit", "run", str(script), *options]
    return int(streamlit_cli.main() or 0)


if __name__ == "__main__":
    render_app()
