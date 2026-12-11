# GMM-XAI

[![PyPI](https://img.shields.io/pypi/v/gmm-xai.svg)](https://pypi.org/project/gmm-xai/)
[![Python](https://img.shields.io/pypi/pyversions/gmm-xai.svg)](https://pypi.org/project/gmm-xai/)
[![Tests](https://github.com/Naviden/GMM-XAI/actions/workflows/tests.yml/badge.svg)](https://github.com/Naviden/GMM-XAI/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

GMM-XAI explains fitted tabular classifiers through class-conditional
Gaussian--categorical mixtures. It supports continuous, integer, binary, and
categorical pandas columns and exposes global plain-fact, local plain-fact,
contrastive, and counterfactual explanations through one small API.

```bash
pip install gmm-xai
```

```python
from gmm_xai import GMMXAI

xai = GMMXAI(model, random_state=42).fit(X_train)
explanation = xai.explain(X_test.iloc[0])

print(explanation.text)
print(explanation.data.distances)
```

`model` is any already-fitted classifier that accepts the raw pandas columns
through `predict`; a scikit-learn `Pipeline` is convenient for mixed data.
Feature types are inferred automatically and can be overridden when an
integer-coded column is actually categorical.

**Hosted demo:** [generate GMM-XAI explanations in the browser](https://gmm-xai-demo.vercel.app/)
([source and local preview instructions](reviewer-demo/README.md)).

**Reviewer quick start:** [install and run the full local GMM-XAI Research
Gym](docs/RESEARCH_GYM.md).

![GMM-XAI explanation workbench](docs/images/gmm-xai-workbench.png)

The package provides four complementary views from one fitted representation:

- **Global explanation:** the full GMM-derived distribution and median profile of every predicted class.
- **Local plain-fact explanation:** a query compared with every global GMM class-median profile.
- **Counterfactual explanation:** the nearest domain-repaired GMM candidate found that attains a chosen alternative black-box output.
- **Contrastive explanation:** an explicit comparison of why the fact class P is favored over a selected foil class Q.

The default `GMMXAI` facade uses the pure-Python Gaussian--categorical backend,
selects mixture size by BIC, and does not require R. The lower-level
`GMMExplainer` remains available for reproducing the original numeric
R/`mclust` implementation.

## Example output

### Global class profiles

![Global GMM class profiles](docs/images/global_explanation.png)

### Local plain-fact explanation

![Local plain-fact GMM explanation](docs/images/local_explanation.png)

Both visualizations use one implementation and one feature order. They show:

- original-scale feature minima and maxima;
- transparent samples from the fitted class-conditional mixtures, clipped to
  the displayed background-data range;
- black class-median profiles with the original red/blue class markers;
- binary features rendered strictly at 0 or 1 for samples and class medians;
- features ordered by mean held-out permutation importance;
- the query as a yellow profile in the local explanation.

The canonical figures retain the visual grammar of the original Rice
experiment. The old notebook reordered the class samples by feature importance
but left the query values in their original column order. This implementation
corrects that feature-to-query alignment and tests it explicitly.

## Method

1. Start with a fitted classifier and a representative background dataset.
2. Obtain the classifier's predictions for the background observations.
3. Infer or declare the role of every raw feature.
4. Fit one Gaussian--categorical mixture to the observations assigned to each
   **predicted** class.
5. Select the component count by BIC, or fix it explicitly.
6. Draw deterministic samples from each fitted mixture.
7. Build numeric intervals and categorical probability profiles.
8. Compare a local query with the same global class profiles.
9. For a counterfactual, search alternative-class GMM samples for the nearest
   domain-valid candidate that the black box assigns to the requested target.
10. For a contrastive explanation, decompose the query's weighted proximity to
    the fact and foil global profiles.

Grouping by model predictions is intentional: the explanation describes the black-box decision behavior rather than the empirical ground-truth class distribution.

## Requirements

- Python 3.10 or newer.
- A fitted classifier with `predict`; `predict_proba` improves behavioral
  feature weighting but is not required.
- pandas input with named columns.

R is **not** required for the default `GMMXAI` API. R 4.4.1 and `mclust` 6.1.1
are needed only for the legacy numeric `GMMExplainer` and exact paper
reproduction.

The 301 KB Rice reference dataset is bundled with attribution, so the included
demonstration does not make a network request.

## Installation

Install the library from PyPI:

```bash
python -m pip install gmm-xai
```

To run the local Streamlit workbench as well:

```bash
python -m pip install "gmm-xai[gym]"
gmm-xai-gym
```

For development from source:

```bash
git clone https://github.com/Naviden/GMM-XAI.git
cd GMM-XAI
python -m pip install -e ".[dev,gym]"
pytest -q
```

### Optional R/`mclust` reference backend

Restore the pinned R dependency only when using `GMMExplainer` or reproducing
the numeric reference experiments:

```bash
Rscript -e 'install.packages("renv", repos="https://cloud.r-project.org")'
Rscript -e 'renv::restore(prompt = FALSE)'
Rscript src/gmm_xai/r/mclust_backend.R --check
```

## Reproduce both explanations

Run the self-contained Rice experiment that corresponds to the reference
figure:

```bash
gmm-xai-demo --output-dir artifacts/demo
```

Equivalent module form:

```bash
python -m gmm_xai.demo --output-dir artifacts/demo
```

The default query is row 4, matching the historical experiment. A smaller Iris
alternative remains available with `--dataset iris`.

The experiment writes:

```text
artifacts/demo/
├── global_explanation.csv
├── global_explanation.png
├── global_explanation.txt
├── local_contributions.csv
├── local_distances.csv
├── local_explanation.png
├── local_explanation.txt
├── model_selection.csv
├── query.csv
└── run_metrics.json
```

`run_metrics.json` records package versions, the seed, dataset dimensions, held-out accuracy, stage-level execution times, and total experiment time.

## Python API

```python
from gmm_xai import GMMXAI

# `model` is already fitted. X_train keeps its original pandas columns.
xai = GMMXAI(model, random_state=42).fit(
    X_train,
    X_evaluation=X_validation,  # optional; used for behavioral weights
)

row = X_test.iloc[0]
local = xai.explain(row)  # local plain-fact is the default
contrastive = xai.explain(row, mode="contrastive")
counterfactual = xai.explain(row, mode="counterfactual")
global_patterns = xai.explain(mode="global")

print(local)                    # deterministic explanation text
print(local.data.distances)     # complete machine-readable result
print(contrastive.data.differences)
print(counterfactual.data.counterfactual)
print(global_patterns.data.profiles)
```

Return all four modes together when that is more convenient:

```python
explanations = xai.explain_all(row, audience="Layperson")
for name, explanation in explanations.items():
    print(name, explanation.text)
```

Feature roles are inferred from pandas dtypes. Override only ambiguous
columns, such as integer-coded categories:

```python
xai = GMMXAI(
    model,
    feature_types={"region_code": "categorical"},
).fit(X_train)
```

Advanced users can import `MixedGMMExplainer`, `MixedMixtureBackend`, or the
legacy `GMMExplainer` directly for full control over fitting and output tables.

## Interpretation

### Global explanation

Each translucent line is a sample from a class-conditional mixture. The thicker class line is the sample median for each feature. The machine-readable table also reports the 2.5th and 97.5th percentiles, clipped to the observed background range for display.

### Local explanation

The figure overlays the yellow query on the complete sampled class
distributions and their black class-median profiles. For the machine-readable
local analysis, GMM-XAI measures the query against those same global
class-median profiles using a weighted normalized Euclidean distance. The
weights are the absolute feature importances normalized to sum to one. Nearest
generated samples are retained only as neighborhood diagnostics; they do not
define the similarity profile.

`local_distances.csv` ranks the global class-median profiles and also records a
nearest-neighbor distance diagnostic. `local_contributions.csv` decomposes each
query-to-global-median distance by feature.

This is a local **plain-fact profile explanation**: it explains the observed
black-box output through similarity to the fitted prediction patterns. It is
distinct from the explicit contrastive and counterfactual modes available in
the research gym and Python API.

### Counterfactual explanation

Counterfactual candidates are drawn from alternative class-conditional GMMs,
clipped to observed feature ranges, rounded for declared integer features, and
thresholded for declared binary features. A candidate is valid only when the
black box predicts its target class. The returned result is the closest valid
candidate found in this finite set; it is not claimed to be globally minimal,
causally feasible, or actionable.

### Contrastive explanation

Contrastive mode answers “why the factual class P rather than foil class Q?”
using the query's distances to the two global GMM median profiles. Positive
feature-level contrastive advantage means that a feature places the query
closer to P than Q after importance weighting. This is associative evidence
about black-box prediction patterns, not a causal explanation.

### Template-based textual explanations

Every explanation plot has a deterministic textual companion. The text is
assembled from fixed templates, class profiles, feature importance, and the
same distances used by the machine-readable explanation; no language model is
called. Local text reports the predicted-class similarity and the next-best
class similarity, then names the strongest high-importance profile matches.

Local plain-fact mode also separates two complementary questions. A
model-specific trace explains how the fitted classifier computed its output;
for random forests, the average root probability plus all per-feature path
contributions exactly reconstructs the reported forest probability. The GMM
text then states whether the instance is typical of the predicted class's
global profile. A closer alternative median is described as a boundary or
atypical profile—not as evidence that the classifier should have returned the
alternative class.

The similarity percentage is `100 * (1 - d)`, bounded to `[0, 100]`, where `d`
is the weighted Euclidean distance between the normalized query and the global
class-median profile shown in the plot. It is a transparent GMM-XAI similarity
score, not a model probability or calibrated confidence.

## Validation

Run the automated suite:

```bash
MPLBACKEND=Agg pytest -q
```

The tests cover:

- R availability and the `mclust` execution contract;
- class-complete model fitting and sampling;
- finite global summaries;
- aligned features and classes in local explanations;
- per-feature distance decomposition;
- successful rendering of both canonical PNG visualizations;
- exact alignment of query values with importance-ordered feature labels;
- reproducible mixed-numeric gym datasets and all selectable black boxes;
- valid, domain-repaired counterfactual targets and deterministic contrastive evidence;
- rendering tests for counterfactual and P-rather-than-Q plots;
- complete R-backed local/global gym explanations and Streamlit rendering tests;
- deterministic technical and layperson templates with audience-appropriate UI labels;
- automatic and overridden mixed-feature typing;
- native Gaussian--categorical fitting and support-valid samples;
- the concise `GMMXAI(...).fit(...).explain(...)` public workflow.

GitHub Actions executes the tests and the complete demonstration from a fresh Python/R environment, then uploads all generated explanation artifacts.

## Reproducibility choices

- The Python and R samplers receive explicit seeds.
- R package versions are locked with `renv`.
- Python dependency ranges and the supported Python version are declared in `pyproject.toml`.
- Feature ordering is computed once and reused for samples, profiles, labels, query values, and weights.
- Preprocessing is fitted once on the supplied background data.
- Permutation importance uses one process for portability and deterministic execution.
- Every experiment logs stage and total execution times.

## Demonstration dataset

The canonical example uses the UCI **Rice (Cammeo and Osmancik)** dataset:
3,810 observations, seven morphological features, and two classes. It is
distributed under CC BY 4.0 and included in `src/gmm_xai/data/` for offline
reproduction.

- UCI dataset page: <https://archive.ics.uci.edu/dataset/545/rice+cammeo+and+osmancik>
- DOI: <https://doi.org/10.24432/C5MW4Z>
- Citation: *Rice (Cammeo and Osmancik) [Dataset]*, UCI Machine Learning Repository, 2019.

## Current scope and limitations

- Classification only.
- Continuous, integer, binary, and nominal categorical pandas columns are
  supported. Integer-coded nominal columns should be declared explicitly.
- At least two predicted classes and three background observations per predicted class.
- The quality of an explanation depends on the representativeness of the background data.
- Numeric Gaussian draws are projected to the observed training domain;
  integer and binary values are repaired to their declared types. Categorical
  values are sampled directly from component-specific probability masses, not
  from arbitrary one-hot coordinates.
- The native backend uses diagonal numeric covariance by default and
  conditionally independent categorical emissions within each component.
  Complex high-order dependence may require a richer model.
- Counterfactual search is finite and observational. It provides black-box
  validity and proximity, not causal feasibility, actionability, diversity, or
  a global minimality guarantee.

## Repository layout

```text
src/gmm_xai/
├── api.py                   # concise GMMXAI facade
├── backend.py               # checked Rscript interface
├── data/                    # attributed Rice reference dataset
├── demo.py                  # self-contained Rice/Iris experiments
├── explainer.py             # plain-fact, counterfactual, and contrastive API
├── feature_space.py         # mixed-feature validation and projection
├── gym_app.py               # interactive local Streamlit interface
├── mixed_backend.py         # pure-Python Gaussian--categorical EM
├── mixed_explainer.py       # native mixed-data explanation engine
├── research_gym.py          # synthetic experiment engine and diagnostics
└── r/mclust_backend.R       # reference fitting and sampling backend
tests/                       # end-to-end and visualization tests
docs/images/                 # verified example output
legacy/                      # preserved exploratory notebooks and artifacts
```

The historical notebooks are retained for provenance in [`legacy/`](legacy/README.md), but they are not part of the supported pipeline. New experiments should use the package API or the demo command.

## Research status

GMM-XAI is a reproducible research implementation. Before using its outputs in high-stakes decisions, validate explanation stability across background samples, seeds, component limits, and alternative explanation methods.
