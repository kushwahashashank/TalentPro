"""Candidate listing, resume download, and deletion endpoints."""

from __future__ import annotations

import logging
import tempfile
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import RedirectResponse

from talent_pro.api.deps import AppServices, get_services
from talent_pro.ingestion.cleaner import clean_text
from talent_pro.ingestion.loaders import SUPPORTED_EXTENSIONS, DocumentLoadError, load_resume
from talent_pro.schemas import (
    CandidatesListResponse,
    CandidateSummarySchema,
    DeleteCandidateResponse,
    ResumeDownloadResponse,
    ResumeOriginalPreviewResponse,
    ResumePreviewResponse,
)
from talent_pro.storage.original_preview import (
    OriginalPreviewError,
    infer_resume_suffix,
    render_original_preview,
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


def _preview_suffix(source_file: str | None, mime_type: str | None) -> str:
    return infer_resume_suffix(source_file, mime_type)


@router.get("/candidates/{candidate_id}/resume/preview", response_model=ResumePreviewResponse)
def get_candidate_resume_preview(
    candidate_id: str,
    services: AppServices = Depends(get_services),
) -> ResumePreviewResponse:
    """Return extracted text for in-page resume preview without exposing downloadable URLs."""
    resume_store = getattr(services, "resume_store", None)
    if resume_store is not None:
        downloaded = resume_store.download_resume_bytes(candidate_id)
        if downloaded is not None:
            record, content = downloaded
            suffix = _preview_suffix(record.source_file, record.mime_type)
            try:
                with tempfile.TemporaryDirectory() as tmp_dir:
                    tmp_path = Path(tmp_dir) / f"resume{suffix}"
                    tmp_path.write_bytes(content)
                    loaded = load_resume(tmp_path, min_text_chars=1)
                cleaned = clean_text(
                    loaded.text,
                    page_texts=loaded.page_texts,
                    strict=False,
                )
                return ResumePreviewResponse(
                    candidate_id=record.candidate_id,
                    source_file=record.source_file,
                    mime_type=record.mime_type,
                    size_bytes=record.size_bytes if record.size_bytes is not None else len(content),
                    text=cleaned or loaded.text,
                    source="supabase",
                )
            except DocumentLoadError as exc:
                logger.warning(
                    "Failed to extract preview text from Supabase file for %s: %s",
                    candidate_id,
                    exc,
                )

    fallback = services.repository.get_candidate_resume_fallback(candidate_id)
    if fallback is not None:
        return ResumePreviewResponse(
            candidate_id=fallback["candidate_id"],
            candidate_name=fallback.get("candidate_name"),
            source_file=fallback.get("source_file"),
            mime_type=None,
            size_bytes=None,
            text=fallback["text"],
            source="vectorstore_chunks",
        )

    raise HTTPException(
        status_code=404,
        detail=f"Resume preview for candidate '{candidate_id}' not found.",
    )


@router.get(
    "/candidates/{candidate_id}/resume/original",
    response_model=ResumeOriginalPreviewResponse,
)
def get_candidate_resume_original_preview(
    candidate_id: str,
    services: AppServices = Depends(get_services),
) -> ResumeOriginalPreviewResponse:
    """Return formatted/rasterized original resume content for same-page viewing without download URLs."""
    resume_store = getattr(services, "resume_store", None)
    if resume_store is None:
        raise HTTPException(
            status_code=503,
            detail="Original resume storage is not configured.",
        )

    downloaded = resume_store.download_resume_bytes(candidate_id)
    if downloaded is None:
        raise HTTPException(
            status_code=404,
            detail=f"Original resume file for candidate '{candidate_id}' not found.",
        )

    record, content = downloaded
    try:
        rendered = render_original_preview(
            content,
            source_file=record.source_file,
            mime_type=record.mime_type,
        )
    except OriginalPreviewError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    return ResumeOriginalPreviewResponse(
        candidate_id=record.candidate_id,
        source_file=record.source_file,
        mime_type=record.mime_type,
        size_bytes=record.size_bytes if record.size_bytes is not None else len(content),
        render_mode=rendered.render_mode,
        pages=rendered.pages,
        html=rendered.html,
        text=rendered.text,
        page_count=rendered.page_count,
        truncated=rendered.truncated,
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