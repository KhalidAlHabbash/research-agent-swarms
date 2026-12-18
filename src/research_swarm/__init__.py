"""Auditable multi-agent research with cloud and on-premises models."""
from .models import Completion, Evaluation, Evaluator, Limits, LLMProvider, ModelSpec, ResearchResult, SearchHit, SearchProvider
from .providers import GEvalEvaluator, LiteLLMClient, StaticSearch, TavilySearch
from .store import RunConflict, RunNotFound, SQLiteStore
from .swarm import ResearchSwarm

__all__ = [
    "Completion", "Evaluation", "Evaluator", "GEvalEvaluator", "Limits", "LLMProvider",
    "LiteLLMClient", "ModelSpec", "ResearchResult", "ResearchSwarm", "RunConflict",
    "RunNotFound", "SQLiteStore", "SearchHit", "SearchProvider", "StaticSearch", "TavilySearch",
]
