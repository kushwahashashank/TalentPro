"""Resume upload and ingestion endpoint."""

from __future__ import annotations

import tempfile
from pathlib import Path

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile

from talent_pro.api.deps import AppServices, get_services, resolve_llm_client
from talent_pro.ingestion.pipeline import SUPPORTED_EXTENSIONS, ResumeIngestionPipeline
from talent_pro.schemas import IngestResultSchema, ProviderName

router = APIRouter(tags=["ingestion"])

MAX_UPLOAD_BYTES = int(2.5 * 1024 * 1024)  # 2.5 MB per file


@router.post("/ingest", response_model=IngestResultSchema)
def ingest_resume_upload(
    file: UploadFile = File(...),
    force: bool = Form(False),
    provider: ProviderName = Form("groq"),
    services: AppServices = Depends(get_services),
) -> IngestResultSchema:
    safe_name = Path(file.filename or "").name.strip()
    if not safe_name or safe_name in {".", ".."}:
        raise HTTPException(status_code=400, detail="Missing or invalid filename.")

    suffix = Path(safe_name).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        allowed = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{suffix}'. Allowed: {allowed}.",
        )

    data = file.file.read(MAX_UPLOAD_BYTES + 1)
    if not data:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Uploaded file exceeds the 2.5 MB limit.")

    init_warnings: list[str] = []
    llm_client = resolve_llm_client(provider, init_warnings)

    pipeline = ResumeIngestionPipeline(
        settings=services.settings,
        repository=services.repository,
        dense_embedder=services.dense_embedder,
        sparse_embedder=services.sparse_embedder,
        llm_client=llm_client,
        resume_store=services.resume_store,
    )

    with tempfile.TemporaryDirectory(prefix="talent_pro_upload_") as tmp_dir:
        dest = Path(tmp_dir) / safe_name
        dest.write_bytes(data)
        with services.embed_lock:
            result = pipeline.ingest_file(dest, force=force, dry_run=False)

    if result.status == "rejected":
        raise HTTPException(
            status_code=422,
            detail=result.error or result.reason or "Uploaded file does not appear to be a resume.",
        )

    return IngestResultSchema(
        source_file=result.source_file,
        status=result.status,
        candidate_id=result.candidate_id,
        candidate_id_basis=result.candidate_id_basis,
        extraction_source=result.extraction_source,
        chunk_count=result.chunk_count,
        dropped_sections=list(result.dropped_sections),
        warnings=[*init_warnings, *result.warnings],
        reason=result.reason,
        error=result.error,
        resume_stored=result.resume_stored,
    )