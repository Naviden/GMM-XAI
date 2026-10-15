# GMM-XAI Local Research Gym

The research gym is a local Streamlit application for interactively testing
GMM-XAI on synthetic and standard tabular datasets. All model fitting and
explanation generation run on the reviewer's computer; no hosted service or
API key is required.

## Prerequisites

- Python 3.10 or newer (Python 3.11 is used in continuous integration)
- R 4.4.x
- Git

## Install

Clone the repository and create an isolated Python environment:

```bash
git clone https://github.com/Naviden/GMM-XAI.git
cd GMM-XAI
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[gym]"
```

On Windows PowerShell, activate the environment with
`.venv\Scripts\Activate.ps1` instead.

Install the locked R dependency in the user's R library:

```bash
Rscript -e 'dir.create(Sys.getenv("R_LIBS_USER"), recursive=TRUE, showWarnings=FALSE)'
Rscript -e 'install.packages("renv", repos="https://cloud.r-project.org", lib=Sys.getenv("R_LIBS_USER"))'
Rscript -e 'renv::restore(prompt = FALSE)'
Rscript src/gmm_xai/r/mclust_backend.R --check
```

The final command should report the active R version and `mclust` version.
Using the personal library avoids permission errors from a protected system R
installation, particularly on macOS.

## Launch

With the Python environment active, run:

```bash
gmm-xai-gym
```

The application binds to `127.0.0.1` and Streamlit opens it in the default
browser. If the browser does not open automatically, use the local URL printed
in the terminal (normally <http://127.0.0.1:8501>).

The equivalent direct Streamlit command is:

```bash
python -m streamlit run src/gmm_xai/gym_app.py \
  --server.address 127.0.0.1 \
  --browser.gatherUsageStats false
```

## What reviewers can reproduce

The interface provides:

- synthetic data with configurable continuous, integer, and binary variables;
- Rice, Iris, Breast Cancer Wisconsin, Wine, and Titanic datasets;
- random forest, gradient boosting, logistic regression, and RBF-SVM black boxes;
- local and global plain-fact explanations;
- formal counterfactual and P-rather-than-Q contrastive explanations;
- a matched LIME comparison for local plain-fact explanations;
- deterministic template-based technical or layperson text;
- model-specific decision evidence and a conceptual classifier animation; and
- downloads of the data, figures, tables, prose, and run metadata.

Rice is bundled with the package. Iris, Breast Cancer Wisconsin, and Wine are
bundled with scikit-learn. Titanic requires internet access on first use only
and is then read from the local scikit-learn/OpenML cache.

## Verify the installation

Run the gym-focused automated checks without opening a browser:

```bash
MPLBACKEND=Agg python -m unittest tests.test_research_gym -v
```

To stop the running application, return to its terminal and press `Ctrl+C`.

## Scope

The current gym supports continuous, integer, and binary inputs. Arbitrary
multi-class categorical variables are not exposed in this interface because
the published numeric GMM pipeline cannot generate them without a dedicated
mixed-data representation. Counterfactual search is finite and observational:
it checks black-box target validity and declared feature domains, but it does
not claim causal feasibility, actionability, or global minimality.
