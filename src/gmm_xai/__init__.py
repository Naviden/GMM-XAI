"""GMM-XAI public API."""

from .backend import BackendResult, MclustBackend, MclustBackendError
from .explainer import (
    ContrastiveExplanation,
    CounterfactualExplanation,
    GMMExplainer,
    LocalExplanation,
)

__all__ = [
    "BackendResult",
    "ContrastiveExplanation",
    "CounterfactualExplanation",
    "GMMExplainer",
    "LocalExplanation",
    "MclustBackend",
    "MclustBackendError",
]

__version__ = "0.1.0"
