# GMM-XAI

GMM-XAI explains tabular classifiers through class-conditional Gaussian mixture models. It combines a Python API for black-box prediction, validation, feature importance, and visualization with an R [`mclust`](https://mclust-org.github.io/mclust/) backend for model selection and sampling.

The repository provides one tested pipeline for two complementary views:

- **Global explanation:** the full GMM-derived distribution and median profile of every predicted class.
- **Local explanation:** a query compared with its nearest sampled neighborhood from every predicted class.

The reference backend preserves `mclust`'s covariance-model family and selects the number of components and covariance parameterization by maximizing the `mclust` BIC.

## Example output

### Global class profiles

![Global GMM class profiles](docs/images/global_explanation.png)

### Local contrastive explanation

![Local contrastive GMM explanation](docs/images/local_explanation.png)

Both visualizations use one implementation and one feature order. They show:

- original-scale feature minima and maxima;
- transparent samples from the fitted class-conditional mixtures;
- class profiles with consistent colors;
- features ordered by absolute held-out permutation importance;
- the query as a yellow profile in the local explanation.

## Method

1. Start with a fitted classifier and a numeric background dataset.
2. Obtain the classifier's predictions for the background observations.
3. Fit a min-max transformation to the background features.
4. Fit one `mclust` model to the transformed observations assigned to each **predicted** class.
5. Let `mclust` select the covariance model and component count using its maximum-BIC convention.
6. Draw deterministic samples from each fitted mixture.
7. Build global summaries from the complete class samples.
8. Build a local contrastive explanation from the nearest sampled neighborhood of each class.

Grouping by model predictions is intentional: the explanation describes the black-box decision behavior rather than the empirical ground-truth class distribution.

## Requirements

- Python 3.10 or newer; Python 3.11 is used in CI.
- R 4.4.1 for the locked reference environment.
- `mclust` 6.1.1, pinned in [`renv.lock`](renv.lock).

No external dataset is needed for the included demonstration.

## Installation

Clone the repository and create an isolated Python environment:

```bash
git clone https://github.com/Naviden/GMM-XAI.git
cd GMM-XAI
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

Restore the pinned R dependency:

```bash
Rscript -e 'install.packages("renv", repos="https://cloud.r-project.org")'
Rscript -e 'renv::restore(prompt = FALSE)'
```

Confirm that Python can reach the reference backend:

```bash
Rscript src/gmm_xai/r/mclust_backend.R --check
```

Expected output includes the active R and `mclust` versions.

## Reproduce both explanations

Run the self-contained Iris experiment:

```bash
gmm-xai-demo --output-dir artifacts/demo
```

Equivalent module form:

```bash
python -m gmm_xai.demo --output-dir artifacts/demo
```

The experiment writes:

```text
artifacts/demo/
├── global_explanation.csv
├── global_explanation.png
├── local_contributions.csv
├── local_distances.csv
├── local_explanation.png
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

local = explainer.explain_local(X_test.iloc[[0]], neighbors_per_class=50)
explainer.plot_local(local, "local_explanation.png")

print(local.distances)
print(local.contributions)
print(explainer.model_selection_)
print(explainer.timings_)
```

The Python-to-R boundary is deliberately out of process. `Rscript` receives a validated feature table, fits and samples the reference models, and writes explicit result tables. Python checks the R exit status and verifies every expected output before using it. `rpy2` is not required.

## Interpretation

### Global explanation

Each translucent line is a sample from a class-conditional mixture. The thicker class line is the sample median for each feature. The machine-readable table also reports the 2.5th and 97.5th percentiles, clipped to the observed background range for display.

### Local explanation

For each class, GMM-XAI finds the synthetic samples nearest to the query using a weighted normalized Euclidean distance. The weights are the absolute feature importances normalized to sum to one. The local class profile is the feature-wise median of that neighborhood.

`local_distances.csv` ranks the class neighborhoods. `local_contributions.csv` decomposes each query-to-profile distance by feature.

This is a **contrastive profile explanation**. It is not a causal explanation, a counterfactual guarantee, or a proof that changing a feature will change the model prediction.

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

## Current scope and limitations

- Classification only.
- Numeric, finite tabular features only.
- At least two predicted classes and three background observations per predicted class.
- The quality of an explanation depends on the representativeness of the background data.
- Gaussian mixtures have unbounded support; percentile intervals are clipped to the observed background range only for visualization.
- Categorical features require a future mixed-data treatment. Passing arbitrary one-hot columns to a Gaussian sampler can produce invalid intermediate category values.
- The current local explanation is neighborhood-based and should not be described as a causal or actionable counterfactual.

## Repository layout

```text
src/gmm_xai/
├── backend.py               # checked Rscript interface
├── demo.py                  # self-contained reproducible experiment
├── explainer.py             # global/local API and canonical plots
└── r/mclust_backend.R       # reference fitting and sampling backend
tests/                       # end-to-end and visualization tests
docs/images/                 # verified example output
legacy/                      # preserved exploratory notebooks and artifacts
```

The historical notebooks are retained for provenance in [`legacy/`](legacy/README.md), but they are not part of the supported pipeline. New experiments should use the package API or the demo command.

## Research status

GMM-XAI is a reproducible research implementation. Before using its outputs in high-stakes decisions, validate explanation stability across background samples, seeds, component limits, and alternative explanation methods.
