"""Candidate listing and deletion endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException

from talent_pro.api.deps import AppServices, get_services
from talent_pro.schemas import (
    CandidatesListResponse,
    CandidateSummarySchema,
    DeleteCandidateResponse,
)

router = APIRouter(tags=["candidates"])


@router.get("/candidates", response_model=CandidatesListResponse)
def list_candidates(services: AppServices = Depends(get_services)) -> CandidatesListResponse:
    rows = services.repository.list_candidate_summaries()
    total_chunks = sum(int(r.get("chunk_count", 0)) for r in rows)
    return CandidatesListResponse(
        total_candidates=len(rows),
        total_chunks=total_chunks,
        candidates=[CandidateSummarySchema(**r) for r in rows],
    )


@router.delete("/candidates/{candidate_id}", response_model=DeleteCandidateResponse)
def delete_candidate(
    candidate_id: str,
    services: AppServices = Depends(get_services),
) -> DeleteCandidateResponse:
    existing = services.repository.find_by_candidate_id(candidate_id)
    if existing is None:
        raise HTTPException(status_code=404, detail=f"Candidate '{candidate_id}' not found.")
    services.repository.delete_candidate(candidate_id)
    return DeleteCandidateResponse(candidate_id=candidate_id, deleted=True)