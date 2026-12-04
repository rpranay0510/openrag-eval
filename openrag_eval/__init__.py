"""OpenRAG-Eval: transparent, provider-agnostic RAG evaluation."""

from .evaluator import evaluate_records
from .metrics import retrieval_metrics

__all__ = ["evaluate_records", "retrieval_metrics"]
__version__ = "0.1.0"
