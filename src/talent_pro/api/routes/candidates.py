"""Candidate listing, resume download, and deletion endpoints."""

from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import RedirectResponse

from talent_pro.api.deps import AppServices, get_services
from talent_pro.schemas import (
    CandidatesListResponse,
    CandidateSummarySchema,
    DeleteCandidateResponse,
    ResumeDownloadResponse,
)

logger = logging.getLogger(__name__)

router = APIRouter(tags=["candidates"])


@router.get("/candidates", response_model=CandidatesListResponse)
def list_candidates(services: AppServices = Depends(get_services)) -> CandidatesListResponse:
    rows = services.repository.list_candidate_summaries()
    total_chunks = sum(int(r.get("chunk_count", 0)) for r in rows)

    stored_ids: set[str] = set()
    resume_store = getattr(services, "resume_store", None)
    if resume_store is not None and rows:
        try:
            stored_ids = resume_store.list_stored_candidate_ids(
                [str(r.get("candidate_id")) for r in rows if r.get("candidate_id")]
            )
        except Exception as exc:
            logger.warning("Failed to list stored resume IDs from Supabase: %s", exc)

    return CandidatesListResponse(
        total_candidates=len(rows),
        total_chunks=total_chunks,
        candidates=[
            CandidateSummarySchema(
                **r,
                has_resume_file=str(r.get("candidate_id") or "") in stored_ids,
            )
            for r in rows
        ],
    )


@router.get("/candidates/{candidate_id}/resume", response_model=None)
def get_candidate_resume_link(
    candidate_id: str,
    download: bool = False,
    redirect: bool = False,
    services: AppServices = Depends(get_services),
) -> ResumeDownloadResponse | RedirectResponse:
    resume_store = getattr(services, "resume_store", None)
    if resume_store is None:
        raise HTTPException(status_code=503, detail="Resume file storage is not configured.")

    signed = resume_store.create_signed_url(candidate_id, download=download)
    if signed is None:
        raise HTTPException(
            status_code=404,
            detail=f"Original resume file for candidate '{candidate_id}' not found.",
        )

    record, download_url = signed
    if redirect:
        return RedirectResponse(url=download_url, status_code=302)

    return ResumeDownloadResponse(
        candidate_id=record.candidate_id,
        source_file=record.source_file,
        mime_type=record.mime_type,
        download_url=download_url,
        expires_in=services.settings.supabase.signed_url_ttl_seconds,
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

    resume_store = getattr(services, "resume_store", None)
    if resume_store is not None:
        try:
            resume_store.delete_resume(candidate_id)
        except Exception as exc:
            logger.warning("Failed to delete resume file from Supabase for %s: %s", candidate_id, exc)

    return DeleteCandidateResponse(candidate_id=candidate_id, deleted=True)