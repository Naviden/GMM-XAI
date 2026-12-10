# GMM-XAI

GMM-XAI explains tabular classifiers through class-conditional Gaussian mixture models. It combines a Python API for black-box prediction, validation, feature importance, and visualization with an R [`mclust`](https://mclust-org.github.io/mclust/) backend for model selection and sampling.

**Hosted demo:** [generate GMM-XAI explanations in the browser](https://gmm-xai-demo.vercel.app/).

**Reviewer quick start:** [install and run the full local GMM-XAI Research
Gym](docs/RESEARCH_GYM.md).

![GMM-XAI explanation workbench](docs/images/gmm-xai-workbench.png)

The repository provides one tested pipeline for four complementary views:

- **Global explanation:** the full GMM-derived distribution and median profile of every predicted class.
- **Local plain-fact explanation:** a query compared with every global GMM class-median profile.
- **Counterfactual explanation:** the nearest domain-repaired GMM candidate found that attains a chosen alternative black-box output.
- **Contrastive explanation:** an explicit comparison of why the fact class P is favored over a selected foil class Q.

The reference backend preserves `mclust`'s covariance-model family and selects the number of components and covariance parameterization by maximizing the `mclust` BIC.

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

1. Start with a fitted classifier and a numeric background dataset.
2. Obtain the classifier's predictions for the background observations.
3. Fit a min-max transformation to the background features.
4. Fit one `mclust` model to the transformed observations assigned to each **predicted** class.
5. Let `mclust` select the covariance model and component count using its maximum-BIC convention.
6. Draw deterministic samples from each fitted mixture.
7. Build global summaries from the complete class samples.
8. Compare a local query with the same global class medians shown in the plot.
9. For a counterfactual, search alternative-class GMM samples for the nearest
   domain-valid candidate that the black box assigns to the requested target.
10. For a contrastive explanation, decompose the query's weighted proximity to
    the fact and foil global profiles.

Grouping by model predictions is intentional: the explanation describes the black-box decision behavior rather than the empirical ground-truth class distribution.

## Requirements

- Python 3.10 or newer; Python 3.11 is used in CI.
- R 4.4.1 for the locked reference environment.
- `mclust` 6.1.1, pinned in [`renv.lock`](renv.lock).

The 301 KB Rice reference dataset is bundled with attribution, so the included
demonstration does not make a network request.

## Installation

Clone the repository and create an isolated Python environment:

```bash
git clone https://github.com/Naviden/GMM-XAI.git
cd GMM-XAI
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[gym]"
```

Restore the pinned R dependency:

```bash
Rscript -e 'dir.create(Sys.getenv("R_LIBS_USER"), recursive=TRUE, showWarnings=FALSE)'
Rscript -e 'install.packages("renv", repos="https://cloud.r-project.org", lib=Sys.getenv("R_LIBS_USER"))'
Rscript -e 'renv::restore(prompt = FALSE)'
```

Creating the personal R library first avoids writing to the protected system
library on macOS.

Confirm that Python can reach the reference backend:

```bash
Rscript src/gmm_xai/r/mclust_backend.R --check
```

Expected output includes the active R and `mclust` versions.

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
from sklearn.ensemble import RandomForestClassifier
from gmm_xai import GMMExplainer

# X_train and X_test must be finite numeric pandas DataFrames.
model = RandomForestClassifier(random_state=42, n_jobs=1)
model.fit(X_train, y_train)

explainer = GMMExplainer(
    model,
    sample_size_per_class=1_000,
    max_components=10,
    random_state=42,
).fit(
    X_train,
    X_evaluation=X_test,
    y_evaluation=y_test,
)

global_table = explainer.explain_global()
explainer.plot_global("global_explanation.png")
global_text = explainer.explain_global_text()

local = explainer.explain_local(X_test.iloc[[0]], neighbors_per_class=50)
explainer.plot_local(local, "local_explanation.png")
local_text = explainer.explain_local_text(local, instance_label=42)

counterfactual = explainer.explain_counterfactual(
    X_test.iloc[[0]],
    target_class=None,  # nearest valid alternative output
)
explainer.plot_counterfactual(counterfactual, "counterfactual_explanation.png")
counterfactual_text = explainer.explain_counterfactual_text(counterfactual)

contrastive = explainer.explain_contrastive(
    X_test.iloc[[0]],
    foil_class=None,  # closest alternative global profile
)
explainer.plot_contrastive(contrastive, "contrastive_explanation.png")
contrastive_text = explainer.explain_contrastive_text(contrastive)

print(local.distances)
print(local.contributions)
print(global_text)
print(local_text)
print(counterfactual_text)
print(contrastive_text)
print(explainer.model_selection_)
print(explainer.timings_)
```

The Python-to-R boundary is deliberately out of process. `Rscript` receives a validated feature table, fits and samples the reference models, and writes explicit result tables. Python checks the R exit status and verifies every expected output before using it. `rpy2` is not required.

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
MPLBACKEND=Agg python -m unittest discover -s tests -v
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
- rejection of unsupported non-numeric input.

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
- Numeric, finite tabular features only.
- At least two predicted classes and three background observations per predicted class.
- The quality of an explanation depends on the representativeness of the background data.
- Gaussian mixtures have unbounded support. Synthetic sample lines and
  percentile intervals are clipped to the observed background range for
  visualization only; model fitting and machine-readable calculations retain
  the original sampled values.
- When feature types are supplied, binary coordinates and class medians are
  thresholded to 0 or 1 in plots and profile comparisons. Counterfactual
  candidates are additionally clipped to observed ranges and rounded according
  to declared integer/binary types. Raw GMM outputs remain available in
  diagnostics; these projections are not a substitute for a mixed-data
  generative model.
- Categorical features require a future mixed-data treatment. Passing arbitrary one-hot columns to a Gaussian sampler can produce invalid intermediate category values.
- Counterfactual search is finite and observational. It provides black-box
  validity and proximity, not causal feasibility, actionability, diversity, or
  a global minimality guarantee.

## Repository layout

```text
src/gmm_xai/
├── backend.py               # checked Rscript interface
├── data/                    # attributed Rice reference dataset
├── demo.py                  # self-contained Rice/Iris experiments
├── explainer.py             # plain-fact, counterfactual, and contrastive API
├── gym_app.py               # interactive local Streamlit interface
├── research_gym.py          # synthetic experiment engine and diagnostics
└── r/mclust_backend.R       # reference fitting and sampling backend
tests/                       # end-to-end and visualization tests
docs/images/                 # verified example output
legacy/                      # preserved exploratory notebooks and artifacts
```

The historical notebooks are retained for provenance in [`legacy/`](legacy/README.md), but they are not part of the supported pipeline. New experiments should use the package API or the demo command.

## Research status

GMM-XAI is a reproducible research implementation. Before using its outputs in high-stakes decisions, validate explanation stability across background samples, seeds, component limits, and alternative explanation methods.
