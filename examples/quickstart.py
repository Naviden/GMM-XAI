"""Minimal mixed-data GMM-XAI example."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from gmm_xai import GMMXAI

rng = np.random.default_rng(42)
y = np.repeat([0, 1], 60)
X = pd.DataFrame(
    {
        "income": rng.normal(np.where(y == 0, 30, 70), 6),
        "visits": rng.integers(1, 5, len(y)) + 4 * y,
        "region": np.where(y == 0, "south", "north"),
    }
)

preprocess = ColumnTransformer(
    [
        ("numeric", StandardScaler(), ["income", "visits"]),
        ("categorical", OneHotEncoder(handle_unknown="ignore"), ["region"]),
    ]
)
model = make_pipeline(preprocess, LogisticRegression()).fit(X, y)

xai = GMMXAI(model, random_state=42).fit(X)
print(xai.explain(X.iloc[0]))
