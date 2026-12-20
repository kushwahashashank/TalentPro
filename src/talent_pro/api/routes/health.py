"""Liveness and readiness endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from talent_pro.api.deps import AppServices, get_services
from talent_pro.schemas import HealthResponse, ReadyResponse

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
def health(services: AppServices = Depends(get_services)) -> HealthResponse:
    return HealthResponse(status="ok", collection=services.repository.collection_name)


@router.get("/ready", response_model=ReadyResponse)
def ready(services: AppServices = Depends(get_services)) -> ReadyResponse:
    try:
        count = services.repository.count_points()
        return ReadyResponse(
            status="ready",
            embedding_model=services.settings.embeddings.dense_model,
            collection=services.repository.collection_name,
            indexed_chunks=count,
        )
    except Exception as exc:
        return ReadyResponse(
            status="not_ready",
            embedding_model=services.settings.embeddings.dense_model,
            collection=services.repository.collection_name,
            indexed_chunks=0,
            error=f"{type(exc).__name__}: {exc}",
        )