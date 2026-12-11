# Changelog

All notable changes to GMM-XAI are documented here.

## 0.1.1 — 2026-12-11

- Normalized user-facing numeric and class-label formatting across global,
  local, contrastive, and counterfactual explanations.
- Removed NumPy scalar representations and scientific notation from lay and
  technical explanation text where plain decimal values are expected.
- Added regression coverage for NumPy float values and integer-valued class
  labels.

## 0.1.0 — 2026-12-10

- First public PyPI release.
- Added the concise `GMMXAI(model).fit(X).explain(x)` interface.
- Added automatic mixed-feature type inference with explicit overrides.
- Added a pure-Python Gaussian--categorical mixture backend.
- Added global, local plain-fact, contrastive, and counterfactual modes.
- Retained the original R/`mclust` numeric backend as an optional legacy API.
- Added deterministic technical and layperson text plus structured results.
- Added Python 3.10--3.13 tests and trusted PyPI publishing automation.
