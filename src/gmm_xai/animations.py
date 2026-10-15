"""Self-contained browser animations for the gym's classifier explanations."""

from __future__ import annotations

from html import escape
from typing import Any

import numpy as np


_PALETTE = ("#2563eb", "#dc2626", "#16a34a", "#d97706")


def algorithm_animation_html(
    decision: Any,
    *,
    audience: str = "Technical",
    model: Any | None = None,
) -> str:
    """Return an accessible, dependency-free animation for one classifier.

    The displayed probabilities and feature effects come from the current
    prediction. Moving shapes explain the model family rather than pretending
    to reproduce high-dimensional geometry on a two-dimensional canvas.
    """

    if audience not in {"Technical", "Layperson"}:
        raise ValueError("audience must be either 'Technical' or 'Layperson'.")
    layperson = audience == "Layperson"
    model_name = str(decision.model_name)
    mechanism = _mechanism_html(
        decision,
        model_name=model_name,
        layperson=layperson,
        model=model,
    )
    bars = _probability_bars(decision.class_scores, layperson=layperson)
    heading = (
        "How the model builds this result"
        if layperson
        else f"{escape(model_name)} computation overview"
    )
    note = (
        "The moving diagram explains the main idea. The percentages and named "
        "measurements come from this case."
        if layperson
        else "Mechanism animation with instance-specific final probabilities. "
        "The diagram is explanatory; the numerical evidence above and below is exact."
    )
    pause_label = "Pause motion" if layperson else "Pause animation"
    aria_label = escape(
        f"Animated explanation of how "
        f"{'the model' if layperson else model_name} produced "
        f"{decision.predicted_class}",
        quote=True,
    )

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
  :root {{ color-scheme: light dark; }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; background: transparent; color: #172033;
    font-family: ui-sans-serif, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }}
  .gxa-card {{ position: relative; overflow: hidden; border: 1px solid #d8deea;
    border-radius: 14px; background: linear-gradient(145deg, #fbfdff, #f3f6fb);
    padding: 18px 20px 16px; min-height: 320px; }}
  .gxa-top {{ display: flex; align-items: flex-start; justify-content: space-between;
    gap: 16px; margin-bottom: 14px; }}
  h2 {{ font-size: 17px; line-height: 1.25; margin: 0 0 4px; color: #111827; }}
  .gxa-note {{ margin: 0; color: #526078; font-size: 12.5px; line-height: 1.4; }}
  .gxa-pause {{ flex: 0 0 auto; font-size: 12px; color: #334155; cursor: pointer;
    user-select: none; border: 1px solid #cbd5e1; border-radius: 999px; padding: 5px 9px;
    background: #fff; }}
  #gxa-pause {{ position: absolute; opacity: 0; pointer-events: none; }}
  #gxa-pause:checked ~ .gxa-top .gxa-pause {{ background: #e5e7eb; }}
  #gxa-pause:checked ~ .gxa-body *, #gxa-pause:checked ~ .gxa-body *::after {{
    animation-play-state: paused !important; }}
  .gxa-body {{ display: grid; grid-template-columns: minmax(0, 1.55fr) minmax(210px, .85fr);
    gap: 18px; align-items: stretch; }}
  .gxa-mechanism, .gxa-results {{ border-radius: 11px; background: rgba(255,255,255,.86);
    border: 1px solid #e2e8f0; min-height: 228px; }}
  .gxa-mechanism {{ padding: 16px; display: flex; flex-direction: column;
    justify-content: center; }}
  .gxa-results {{ padding: 14px 15px; }}
  .gxa-section-title {{ color: #64748b; font-size: 11px; letter-spacing: .07em;
    text-transform: uppercase; font-weight: 750; margin-bottom: 12px; }}
  .gxa-flow {{ display: flex; align-items: center; justify-content: center; gap: 8px; }}
  .gxa-node {{ min-width: 78px; padding: 10px 8px; border-radius: 9px; text-align: center;
    border: 1px solid #cbd5e1; background: #fff; color: #253047; font-size: 12px;
    font-weight: 650; box-shadow: 0 2px 7px rgba(30,41,59,.06); }}
  .gxa-node small {{ display: block; color: #718096; font-weight: 500; margin-top: 3px; }}
  .gxa-arrow {{ width: 26px; height: 2px; position: relative; background: #94a3b8; }}
  .gxa-arrow::before {{ content: ""; position: absolute; right: -1px; top: -3px;
    border-left: 6px solid #94a3b8; border-top: 4px solid transparent;
    border-bottom: 4px solid transparent; }}
  .gxa-arrow::after {{ content: ""; width: 7px; height: 7px; border-radius: 50%;
    position: absolute; left: -2px; top: -2.5px; background: #2563eb;
    animation: gxa-travel 4.8s ease-in-out infinite; }}
  .gxa-bars {{ display: grid; gap: 12px; }}
  .gxa-bar-label {{ display: flex; justify-content: space-between; gap: 8px;
    font-size: 12px; margin-bottom: 4px; }}
  .gxa-track {{ height: 11px; border-radius: 999px; background: #e8edf5; overflow: hidden; }}
  .gxa-fill {{ width: calc(var(--score) * 1%); height: 100%; border-radius: inherit;
    background: var(--color); transform-origin: left; animation: gxa-grow 6s ease-in-out infinite; }}
  .gxa-forest {{ display: grid; grid-template-columns: repeat(6, 28px); gap: 8px;
    justify-content: center; align-items: end; }}
  .gxa-tree {{ position: relative; height: 58px; animation: gxa-tree-vote 6s ease-in-out infinite;
    animation-delay: calc(var(--i) * .28s); opacity: .35; }}
  .gxa-tree::before {{ content: ""; position: absolute; left: 8px; top: 2px; width: 13px;
    height: 13px; border: 2px solid #2563eb; border-radius: 50%; background: #dbeafe; }}
  .gxa-tree::after {{ content: ""; position: absolute; left: 13px; top: 17px; width: 3px;
    height: 38px; background: #64748b; box-shadow: -8px 15px 0 -1px #64748b,
    8px 15px 0 -1px #64748b; }}
  .gxa-chain {{ display: flex; align-items: center; justify-content: center; gap: 6px; flex-wrap: wrap; }}
  .gxa-step {{ padding: 9px 10px; border-radius: 8px; border: 1px solid #cbd5e1;
    background: #fff; font-size: 11.5px; font-weight: 650; opacity: .38;
    animation: gxa-step 6s ease-in-out infinite; animation-delay: calc(var(--i) * .65s); }}
  .gxa-plus {{ color: #64748b; font-weight: 800; }}
  .gxa-features {{ display: grid; gap: 7px; width: min(100%, 330px); margin: 0 auto; }}
  .gxa-feature {{ display: grid; grid-template-columns: 1fr auto; gap: 10px; align-items: center;
    padding: 7px 9px; border-radius: 7px; background: #f8fafc; border: 1px solid #e2e8f0;
    font-size: 11.5px; animation: gxa-feature 6s ease-in-out infinite;
    animation-delay: calc(var(--i) * .45s); }}
  .gxa-value {{ font-variant-numeric: tabular-nums; color: #2563eb; font-weight: 750; }}
  .gxa-svm {{ position: relative; height: 155px; width: min(100%, 360px); margin: 0 auto;
    border-radius: 10px; overflow: hidden; background: #f8fafc; border: 1px solid #e2e8f0; }}
  .gxa-boundary {{ position: absolute; width: 185px; height: 180px; border: 3px solid #64748b;
    border-color: transparent #64748b transparent transparent; border-radius: 50%;
    left: 83px; top: -13px; transform: rotate(12deg); }}
  .gxa-point {{ position: absolute; width: 10px; height: 10px; border-radius: 50%;
    background: var(--color); left: var(--x); top: var(--y); opacity: .8; }}
  .gxa-query {{ position: absolute; width: 15px; height: 15px; border-radius: 50%;
    left: 52%; top: 42%; transform: translate(-50%,-50%); background: #facc15;
    border: 2px solid #111827; z-index: 2; }}
  .gxa-query::after {{ content: ""; position: absolute; inset: -8px; border: 2px solid #f59e0b;
    border-radius: 50%; animation: gxa-ring 2.4s ease-out infinite; }}
  .gxa-caption {{ text-align: center; color: #64748b; font-size: 11.5px; margin-top: 11px; }}
  @keyframes gxa-travel {{ 0%,18% {{ transform: translateX(0); opacity: 0; }}
    35%,70% {{ opacity: 1; }} 82%,100% {{ transform: translateX(24px); opacity: 0; }} }}
  @keyframes gxa-grow {{ 0%,15% {{ transform: scaleX(0); }} 52%,86% {{ transform: scaleX(1); }}
    100% {{ transform: scaleX(0); }} }}
  @keyframes gxa-tree-vote {{ 0%,18%,100% {{ opacity: .28; transform: translateY(0); }}
    35%,70% {{ opacity: 1; transform: translateY(-4px); }} 82% {{ opacity: .45; }} }}
  @keyframes gxa-step {{ 0%,15%,100% {{ opacity: .35; transform: translateY(0); }}
    34%,64% {{ opacity: 1; transform: translateY(-4px); border-color: #2563eb; }} }}
  @keyframes gxa-feature {{ 0%,16%,100% {{ opacity: .42; transform: translateX(0); }}
    34%,68% {{ opacity: 1; transform: translateX(5px); border-color: #93c5fd; }} }}
  @keyframes gxa-ring {{ 0% {{ transform: scale(.45); opacity: .95; }}
    80%,100% {{ transform: scale(2.4); opacity: 0; }} }}
  @media (max-width: 660px) {{ .gxa-body {{ grid-template-columns: 1fr; }}
    .gxa-card {{ min-height: auto; }} .gxa-flow {{ flex-wrap: wrap; }} }}
  @media (prefers-reduced-motion: reduce) {{ * {{ animation-duration: .001ms !important;
    animation-iteration-count: 1 !important; }} }}
  @media (prefers-color-scheme: dark) {{ body {{ color: #e5e7eb; }}
    .gxa-card {{ background: linear-gradient(145deg,#111827,#182235); border-color: #334155; }}
    h2 {{ color: #f8fafc; }} .gxa-note, .gxa-section-title, .gxa-caption {{ color: #a9b6ca; }}
    .gxa-mechanism,.gxa-results,.gxa-node,.gxa-step {{ background: rgba(17,24,39,.82);
      border-color: #40506a; color: #e5e7eb; }}
    .gxa-feature,.gxa-svm {{ background: #172033; border-color: #40506a; }}
    .gxa-pause {{ color: #dbeafe; background: #172033; border-color: #475569; }}
    .gxa-track {{ background: #334155; }} }}
</style>
</head>
<body>
<section class="gxa-card" role="img" aria-label="{aria_label}">
  <input id="gxa-pause" type="checkbox">
  <div class="gxa-top">
    <div><h2>{heading}</h2><p class="gxa-note">{note}</p></div>
    <label class="gxa-pause" for="gxa-pause">{pause_label}</label>
  </div>
  <div class="gxa-body">
    <div class="gxa-mechanism">{mechanism}</div>
    <div class="gxa-results">
      <div class="gxa-section-title">{'Result support' if layperson else 'Final class probabilities'}</div>
      <div class="gxa-bars">{bars}</div>
    </div>
  </div>
</section>
</body>
</html>"""


def _mechanism_html(
    decision: Any,
    *,
    model_name: str,
    layperson: bool,
    model: Any | None,
) -> str:
    if model_name == "Random forest":
        trees = "".join(
            f'<span class="gxa-tree" style="--i:{index}"></span>'
            for index in range(6)
        )
        input_label = "This case" if layperson else "Feature vector"
        combine_label = "Combine answers" if layperson else "Mean leaf probabilities"
        detail = (
            "Trees inspect different measurements"
            if layperson
            else "Bootstrap trees + feature subsets"
        )
        return (
            '<div class="gxa-section-title">'
            + ("Many trees work together" if layperson else "Ensemble voting path")
            + '</div><div class="gxa-flow">'
            f'<div class="gxa-node">{input_label}<small>{detail}</small></div>'
            '<span class="gxa-arrow"></span>'
            f'<div class="gxa-forest">{trees}</div>'
            '<span class="gxa-arrow"></span>'
            f'<div class="gxa-node">{combine_label}<small>{escape(str(decision.predicted_class))}</small></div>'
            "</div>"
        )

    if model_name == "Gradient boosting":
        step_names = (
            ("Starting guess", "Small tree 1", "Small tree 2", "Final adjustment")
            if layperson
            else ("Initial score", "Tree stage 1", "Tree stage 2", "Tree stage M")
        )
        steps = '<span class="gxa-plus">+</span>'.join(
            f'<span class="gxa-step" style="--i:{index}">{escape(name)}</span>'
            for index, name in enumerate(step_names)
        )
        caption = (
            "Each new tree corrects the running answer."
            if layperson
            else "Sequential weak learners add corrections to the decision score."
        )
        return (
            '<div class="gxa-section-title">'
            + ("Improve the answer step by step" if layperson else "Additive boosting stages")
            + f'</div><div class="gxa-chain">{steps}</div>'
            f'<div class="gxa-caption">{caption}</div>'
        )

    if model_name == "Logistic regression":
        evidence = decision.feature_evidence.head(4)
        rows = []
        for index, row in enumerate(evidence.itertuples(index=False)):
            contribution = float(row.linear_score_contribution)
            value = f"{contribution:+.2f}"
            rows.append(
                f'<div class="gxa-feature" style="--i:{index}">'
                f'<span>{escape(str(row.feature))}</span>'
                f'<span class="gxa-value">{value}</span></div>'
            )
        label = "Learned effect" if layperson else "Coefficient × standardized value"
        combine = "Combine" if layperson else "Sum + intercept"
        return (
            f'<div class="gxa-section-title">{label}</div>'
            '<div class="gxa-flow"><div class="gxa-features">'
            + "".join(rows)
            + f'</div><span class="gxa-arrow"></span><div class="gxa-node">{combine}'
            f'<small>{escape(str(decision.predicted_class))}</small></div></div>'
        )

    if model_name == "RBF support vector machine":
        points = []
        coordinates = (
            (12, 22, 0), (20, 67, 0), (32, 42, 0), (68, 18, 1),
            (76, 58, 1), (86, 35, 1), (67, 78, 1), (27, 82, 0),
        )
        for x, y, color_index in coordinates:
            points.append(
                '<span class="gxa-point" '
                f'style="--x:{x}%;--y:{y}%;--color:{_PALETTE[color_index]}"></span>'
            )
        count_text = ""
        if not layperson and model is not None:
            estimator = getattr(model, "steps", [[None, None]])[-1][1]
            counts = getattr(estimator, "n_support_", None)
            if counts is not None:
                count_text = " · " + ", ".join(str(int(value)) for value in counts)
        caption = (
            "The moving rings show comparison with important learned examples."
            if layperson
            else "Conceptual 2-D view of RBF similarity and pairwise boundaries"
            + count_text
        )
        return (
            '<div class="gxa-section-title">'
            + ("Compare with learned examples" if layperson else "Kernel boundary mechanism")
            + f'</div><div class="gxa-svm">{"".join(points)}'
            '<span class="gxa-boundary"></span><span class="gxa-query"></span></div>'
            f'<div class="gxa-caption">{caption}</div>'
        )

    return (
        '<div class="gxa-section-title">Model calculation</div>'
        '<div class="gxa-node">Input → learned rule → result</div>'
    )


def _probability_bars(class_scores: Any, *, layperson: bool) -> str:
    rows = class_scores.sort_values(
        "probability_percent",
        ascending=False,
        kind="stable",
    ).head(4)
    bars = []
    for index, row in enumerate(rows.itertuples(index=False)):
        score = float(np.clip(row.probability_percent, 0.0, 100.0))
        label = escape(str(row.class_label))
        value_label = f"{score:.1f}%"
        bars.append(
            '<div><div class="gxa-bar-label">'
            f'<span>{label}</span><strong>{value_label}</strong></div>'
            '<div class="gxa-track"><div class="gxa-fill" '
            f'style="--score:{score:.6f};--color:{_PALETTE[index % len(_PALETTE)]}"></div>'
            "</div></div>"
        )
    return "".join(bars)
