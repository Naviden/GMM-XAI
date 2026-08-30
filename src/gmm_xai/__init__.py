"""GMM-XAI public API."""

from .backend import BackendResult, MclustBackend, MclustBackendError
from .explainer import GMMExplainer, LocalExplanation

__all__ = [
    "BackendResult",
    "GMMExplainer",
    "LocalExplanation",
    "MclustBackend",
    "MclustBackendError",
]

__version__ = "0.1.0"
