"""OpenRAG-Eval: transparent, provider-agnostic RAG evaluation."""

from ._version import __version__
from .evaluator import evaluate_records
from .metrics import retrieval_metrics

__all__ = ["__version__", "evaluate_records", "retrieval_metrics"]
