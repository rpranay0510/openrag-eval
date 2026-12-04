"""OpenRAG-Eval: transparent, provider-agnostic RAG evaluation."""

from .evaluator import evaluate_records
from .metrics import retrieval_metrics

from ._version import __version__

__all__ = ["evaluate_records", "retrieval_metrics", "__version__"]
