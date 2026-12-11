"""GMM-XAI public API."""

from .api import Explanation, GMMXAI, infer_feature_types
from .backend import BackendResult, MclustBackend, MclustBackendError
from .explainer import (
    ContrastiveExplanation,
    CounterfactualExplanation,
    GMMExplainer,
    LocalExplanation,
)
from .mixed_backend import (
    MixedBackendResult,
    MixedFeatureSchema,
    MixedMixtureBackend,
    MixedMixtureBackendError,
)
from .mixed_explainer import (
    MixedContrastiveExplanation,
    MixedCounterfactualExplanation,
    MixedGMMExplainer,
    MixedGlobalExplanation,
    MixedLocalExplanation,
)

__all__ = [
    "BackendResult",
    "ContrastiveExplanation",
    "CounterfactualExplanation",
    "Explanation",
    "GMMExplainer",
    "GMMXAI",
    "LocalExplanation",
    "MclustBackend",
    "MclustBackendError",
    "MixedBackendResult",
    "MixedContrastiveExplanation",
    "MixedCounterfactualExplanation",
    "MixedFeatureSchema",
    "MixedGMMExplainer",
    "MixedGlobalExplanation",
    "MixedLocalExplanation",
    "MixedMixtureBackend",
    "MixedMixtureBackendError",
    "infer_feature_types",
]

__version__ = "0.1.1"
