"""Shared runtime services and FastAPI dependencies."""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass, field
from typing import Any

from fastapi import HTTPException, Request

from talent_pro.config import PipelineSettings
from talent_pro.embeddings import DenseEmbedderProtocol, SparseEmbedder
from talent_pro.llm.factory import create_llm_client, is_ollama_disabled
from talent_pro.retrieval.hybrid_search import HybridResumeRetriever
from talent_pro.storage import SupabaseResumeStore
from talent_pro.vectorstore import ZillizResumeRepository

logger = logging.getLogger(__name__)


@dataclass
class AppServices:
    settings: PipelineSettings
    repository: ZillizResumeRepository
    dense_embedder: DenseEmbedderProtocol
    sparse_embedder: SparseEmbedder
    retriever: HybridResumeRetriever
    resume_store: SupabaseResumeStore | None = None
    embed_lock: threading.Lock = field(default_factory=threading.Lock)


def get_services(request: Request) -> AppServices:
    return request.app.state.services  # type: ignore[no-any-return]


def resolve_llm_client(provider: str, warnings: list[str]) -> Any:
    """Create the requested LLM client, or return None with a warning if unavailable."""
    if provider == "heuristic":
        return None
    if provider == "ollama" and is_ollama_disabled():
        raise HTTPException(
            status_code=400,
            detail="Ollama provider is disabled in demo mode (available in local mode only).",
        )
    try:
        # Verify kwarg name against create_llm_client signature from Step 0.
        return create_llm_client(provider=provider)
    except Exception as exc:
        logger.warning("Could not initialize LLM provider %r: %s", provider, exc)
        warnings.append("Falling back to heuristic mode due to LLM issues.")
        return None