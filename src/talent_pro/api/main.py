"""FastAPI application entrypoint for TalentPro."""

from __future__ import annotations

import logging
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from talent_pro.api.deps import AppServices
from talent_pro.api.routes import candidates, health, ingest, match
from talent_pro.config import get_pipeline_settings
from talent_pro.embeddings import SparseEmbedder, create_dense_embedder
from talent_pro.retrieval.hybrid_search import HybridResumeRetriever
from talent_pro.storage import SupabaseResumeStore
from talent_pro.vectorstore import ZillizResumeRepository, create_zilliz_client

logger = logging.getLogger(__name__)


def _parse_cors_origins() -> list[str]:
    raw = os.getenv("CORS_ORIGINS",
        "http://localhost:3000,http://127.0.0.1:3000,http://localhost:8501,http://127.0.0.1:8501",)
    return [origin.strip() for origin in raw.split(",") if origin.strip()]


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_pipeline_settings()
    logger.info(
        "Initializing dense embedder (provider=%s, model=%s)...",
        settings.embeddings.provider,
        settings.embeddings.dense_model,
    )
    dense_embedder = create_dense_embedder(
        provider=settings.embeddings.provider,
        model_name=settings.embeddings.dense_model,
        dimension=settings.embeddings.dense_dimension,
        batch_size=settings.embeddings.batch_size,
    )
    sparse_embedder = SparseEmbedder()

    zilliz_client = create_zilliz_client(settings.zilliz)
    repository = ZillizResumeRepository(
        zilliz_client,
        settings.zilliz.collection_name,
        enable_hybrid=settings.embeddings.enable_hybrid,
    )
    # Verify kwargs against HybridResumeRetriever.__init__ signature from Step 0.
    retriever = HybridResumeRetriever(
        repository=repository,
        dense_embedder=dense_embedder,
        sparse_embedder=sparse_embedder,
    )

    resume_store: SupabaseResumeStore | None = None
    if settings.supabase.enabled:
        resume_store = SupabaseResumeStore(settings.supabase)
        logger.info(
            "Supabase resume store enabled (bucket=%s, table=%s).",
            settings.supabase.storage_bucket,
            settings.supabase.table_name,
        )

    app.state.services = AppServices(
        settings=settings,
        repository=repository,
        dense_embedder=dense_embedder,
        sparse_embedder=sparse_embedder,
        retriever=retriever,
        resume_store=resume_store,
    )
    logger.info("TalentPro API ready (collection=%s).", settings.zilliz.collection_name)
    try:
        yield
    finally:
        if resume_store is not None:
            resume_store.close()
        repository.close()
        logger.info("TalentPro API shut down cleanly.")


def create_app() -> FastAPI:
    app = FastAPI(
        title="TalentPro API",
        version="1.0.0",
        description="Hybrid resume retrieval, skill matching, and citation-grounded ranking API.",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=_parse_cors_origins(),
        allow_credentials=False,
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["*"],
    )
    app.include_router(health.router)
    app.include_router(match.router)
    app.include_router(candidates.router)
    app.include_router(ingest.router)
    return app


app = create_app()