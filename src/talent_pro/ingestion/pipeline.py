from __future__ import annotations

import inspect
import json
import logging
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

from talent_pro.config import PipelineSettings, get_pipeline_settings
from talent_pro.embeddings import DenseEmbedderProtocol, SparseEmbedder, create_dense_embedder
from talent_pro.ingestion.chunker import ChunkingConfig, chunk_resume
from talent_pro.ingestion.cleaner import clean_text
from talent_pro.ingestion.loaders import load_resume
from talent_pro.ingestion.metadata_extractor import extract_metadata
from talent_pro.ingestion.resume_validator import validate_is_resume
from talent_pro.skills import canonicalize_skill_display
from talent_pro.storage import SupabaseResumeStore, guess_mime_type
from talent_pro.utils.hashing import derive_candidate_id, sha256_file, sha256_text
from talent_pro.vectorstore import ChunkRecord, ZillizResumeRepository

try:
    from talent_pro.ingestion.chunker import split_into_sections
except ImportError:
    split_into_sections = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".md", ".txt"}
_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")


@dataclass
class IngestionResult:
    source_file: str
    status: Literal["ingested", "replaced", "skipped", "dry_run", "rejected", "failed"]
    candidate_id: str | None = None
    candidate_id_basis: str | None = None
    file_hash: str | None = None
    content_hash: str | None = None
    extraction_source: str | None = None
    chunk_count: int = 0
    dropped_sections: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    dry_run_path: str | None = None
    reason: str | None = None
    error: str | None = None
    resume_stored: bool = False


def _safe_slug(name: str) -> str:
    return _NON_ALNUM_RE.sub("_", name.strip().lower()).strip("_") or "resume"


def _to_dict(obj: Any) -> dict[str, Any]:
    if obj is None:
        return {}
    if isinstance(obj, dict):
        return obj
    if hasattr(obj, "model_dump"):
        return obj.model_dump(mode="json")
    if hasattr(obj, "dict"):
        return obj.dict()
    return dict(vars(obj))


def _first_present(data: dict[str, Any], *keys: str, default: Any = None) -> Any:
    for key in keys:
        if key in data and data[key] is not None:
            return data[key]
    return default


def _normalize_extraction(raw: Any) -> tuple[dict[str, Any], str, list[str]]:
    top = _to_dict(raw)
    if "metadata" in top and isinstance(top["metadata"], dict):
        meta = top["metadata"]
    elif hasattr(raw, "metadata"):
        meta = _to_dict(raw.metadata)
    else:
        meta = top

    extraction_source = str(
        _first_present(top, "extraction_source", "source")
        or _first_present(meta, "extraction_source", "source")
        or "unknown"
    )
    raw_warnings = (
        _first_present(top, "extraction_warnings", "warnings")
        or _first_present(meta, "extraction_warnings", "warnings")
        or []
    )
    return meta, extraction_source, [str(w) for w in raw_warnings]


def _normalize_skills(raw_skills: Any) -> tuple[list[str], list[str]]:
    if not raw_skills:
        return [], []
    display: list[str] = []
    lowered: list[str] = []
    seen: set[str] = set()
    for item in raw_skills:
        text = canonicalize_skill_display(str(item))
        if not text:
            continue
        low = text.lower()
        if low not in seen:
            seen.add(low)
            lowered.append(low)
            display.append(text)
    return lowered, display


def _parse_years_experience(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _build_chunking_config(overrides: dict[str, Any]) -> ChunkingConfig:
    sig = inspect.signature(ChunkingConfig)
    return ChunkingConfig(**{k: v for k, v in overrides.items() if k in sig.parameters})


def _call_chunk_resume(text: str, candidate_id: str, config: ChunkingConfig) -> list[Any]:
    sig = inspect.signature(chunk_resume)
    kwargs: dict[str, Any] = {}
    if "config" in sig.parameters:
        kwargs["config"] = config
    if "candidate_id" in sig.parameters:
        kwargs["candidate_id"] = candidate_id
    elif "source_id" in sig.parameters:
        kwargs["source_id"] = candidate_id
    return list(chunk_resume(text, **kwargs))


def _find_dropped_sections(cleaned_text: str, chunks: list[Any]) -> list[str]:
    if split_into_sections is None:
        return []
    try:
        raw_sections = split_into_sections(cleaned_text)
    except Exception:
        return []

    kept_types = {str(getattr(c, "section", None) or getattr(c, "section_type", "")) for c in chunks}
    dropped: list[str] = []
    for sec in raw_sections:
        sec_type = str(
            sec[0]
            if isinstance(sec, tuple)
            else (getattr(sec, "section", None) or getattr(sec, "section_type", ""))
        )
        if sec_type and sec_type != "header" and sec_type not in kept_types and sec_type not in dropped:
            dropped.append(sec_type)
    return dropped


class ResumeIngestionPipeline:
    def __init__(
        self,
        *,
        settings: PipelineSettings | None = None,
        repository: ZillizResumeRepository | None = None,
        dense_embedder: DenseEmbedderProtocol | None = None,
        sparse_embedder: SparseEmbedder | None = None,
        llm_client: Any = None,
        chunking_config: ChunkingConfig | None = None,
        resume_store: SupabaseResumeStore | None = None,
    ) -> None:
        self._settings = settings or get_pipeline_settings()
        self._repository = repository
        self._dense = dense_embedder
        self._sparse = sparse_embedder or SparseEmbedder()
        self._llm_client = llm_client
        self._chunking_config = chunking_config or _build_chunking_config(self._settings.chunking)
        self._resume_store = resume_store

    def ingest_file(
        self,
        path: Path,
        *,
        force: bool = False,
        dry_run: bool = False,
        output_dir: Path | None = None,
        validate_resume: bool = True,
    ) -> IngestionResult:
        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            return IngestionResult(source_file=path.name, status="skipped", reason=f"unsupported extension {path.suffix}")

        if not dry_run and self._repository is None:
            raise ValueError("ZillizResumeRepository is required when dry_run=False.")

        try:
            file_hash = sha256_file(path)
            doc = load_resume(path)
            cleaned = clean_text(doc.text)
            if not cleaned or not cleaned.strip():
                return IngestionResult(
                    source_file=path.name,
                    status="failed",
                    file_hash=file_hash,
                    error="Cleaned resume text is empty.",
                )

            if validate_resume:
                validation = validate_is_resume(cleaned, llm_client=self._llm_client)
                if not validation.is_resume:
                    logger.info(
                        "Rejected non-resume upload %s (%s, source=%s): %s",
                        path.name,
                        validation.document_type,
                        validation.source,
                        validation.reason,
                    )
                    return IngestionResult(
                        source_file=path.name,
                        status="rejected",
                        file_hash=file_hash,
                        reason=validation.reason,
                        error=(
                            f"Uploaded file does not appear to be a resume "
                            f"({validation.document_type}): {validation.reason}"
                        ),
                    )

            content_hash = sha256_text(cleaned)

            if not dry_run and not force and self._repository is not None:
                existing_by_hash = self._repository.find_by_content_hash(content_hash)
                if existing_by_hash is not None:
                    return IngestionResult(
                        source_file=path.name,
                        status="skipped",
                        candidate_id=existing_by_hash.get("candidate_id"),
                        candidate_id_basis=existing_by_hash.get("candidate_id_basis"),
                        file_hash=file_hash,
                        content_hash=content_hash,
                        reason=f"unchanged content_hash (matches {existing_by_hash.get('source_file')})",
                    )

            raw_extraction = extract_metadata(
                cleaned,
                llm_client=self._llm_client,
                allow_heuristic_fallback=True,
            )
            meta, extraction_source, warnings = _normalize_extraction(raw_extraction)

            # Update aliases below if your metadata schema uses different field names.
            candidate_name = _first_present(meta, "full_name", "name", "candidate_name")
            email = _first_present(meta, "email")
            phone = _first_present(meta, "phone")
            raw_location = _first_present(meta, "location")
            location_display = str(raw_location).strip() if raw_location else None
            location_norm = location_display.lower() if location_display else None
            seniority = str(_first_present(meta, "seniority_level", "seniority", default="unknown")).strip().lower()
            years_exp = _parse_years_experience(
                _first_present(meta, "total_years_exp", "years_experience", "total_years_experience")
            )
            skills_norm, skills_display = _normalize_skills(_first_present(meta, "skills", default=[]))

            candidate_id, id_basis = derive_candidate_id(
                source_path=path,
                email=str(email) if email else None,
                name=str(candidate_name) if candidate_name else None,
                mode=self._settings.ingestion.candidate_id_mode,
            )

            status: Literal["ingested", "replaced", "dry_run"] = "dry_run" if dry_run else "ingested"
            if not dry_run and self._repository is not None:
                existing_cand = self._repository.find_by_candidate_id(candidate_id)
                if existing_cand is not None:
                    status = "replaced"
                    prev_file = existing_cand.get("source_file", "unknown")
                    if prev_file != path.name:
                        warnings.append(
                            f"Replaced existing source_file '{prev_file}' for candidate_id '{candidate_id}' "
                            f"(matched via {id_basis})."
                        )
                        logger.warning("%s: %s", path.name, warnings[-1])

            chunks = _call_chunk_resume(cleaned, candidate_id, self._chunking_config)
            if not chunks:
                return IngestionResult(
                    source_file=path.name,
                    status="failed",
                    candidate_id=candidate_id,
                    candidate_id_basis=id_basis,
                    file_hash=file_hash,
                    content_hash=content_hash,
                    extraction_source=extraction_source,
                    warnings=warnings,
                    error="chunk_resume returned 0 chunks.",
                )

            dropped_sections = _find_dropped_sections(cleaned, chunks)
            if dropped_sections:
                warnings.append(
                    f"Sections dropped (likely below min_chunk_chars={self._chunking_config.min_chunk_chars}): "
                    f"{', '.join(dropped_sections)}"
                )

            records: list[ChunkRecord] = []
            for idx, chunk in enumerate(chunks):
                chunk_id = str(getattr(chunk, "chunk_id"))
                text = str(getattr(chunk, "text"))
                emb_text = str(getattr(chunk, "embedding_text", text))
                section_type = str(getattr(chunk, "section", None) or getattr(chunk, "section_type", "other"))
                chunk_index = int(getattr(chunk, "chunk_index", idx))
                start_char = int(getattr(chunk, "start_char", 0))
                end_char = int(getattr(chunk, "end_char", len(text)))

                payload: dict[str, Any] = {
                    "candidate_id": candidate_id,
                    "candidate_id_basis": id_basis,
                    "source_file": path.name,
                    "file_hash": file_hash,
                    "content_hash": content_hash,
                    "candidate_name": candidate_name,
                    "email": str(email).strip().lower() if email else None,
                    "phone": str(phone).strip() if phone else None,
                    "location": location_norm,
                    "location_display": location_display,
                    "seniority_level": seniority,
                    "years_experience": years_exp,
                    "skills": skills_norm,
                    "skills_display": skills_display,
                    "extraction_source": extraction_source,
                    "chunk_id": chunk_id,
                    "chunk_index": chunk_index,
                    "section_type": section_type,
                    "start_char": start_char,
                    "end_char": end_char,
                    "char_len": len(text),
                    "text": text,
                }
                records.append(ChunkRecord(chunk_id=chunk_id, embedding_text=emb_text, payload=payload))

            if dry_run:
                target_dir = output_dir or self._settings.ingestion.processed_dir
                target_dir.mkdir(parents=True, exist_ok=True)
                ext = path.suffix.lstrip(".").lower()
                dump_path = target_dir / f"{_safe_slug(path.stem)}__{ext}.json"
                dump_payload = {
                    "source_file": path.name,
                    "candidate_id": candidate_id,
                    "candidate_id_basis": id_basis,
                    "file_hash": file_hash,
                    "content_hash": content_hash,
                    "extraction_source": extraction_source,
                    "warnings": warnings,
                    "dropped_sections": dropped_sections,
                    "metadata": meta,
                    "chunk_count": len(records),
                    "chunks": [
                        {
                            "chunk_id": r.chunk_id,
                            "section_type": r.payload["section_type"],
                            "char_len": r.payload["char_len"],
                            "start_char": r.payload["start_char"],
                            "end_char": r.payload["end_char"],
                            "text": r.payload["text"],
                            "embedding_text": r.embedding_text,
                        }
                        for r in records
                    ],
                }
                dump_path.write_text(json.dumps(dump_payload, indent=2, ensure_ascii=False), encoding="utf-8")
                return IngestionResult(
                    source_file=path.name,
                    status="dry_run",
                    candidate_id=candidate_id,
                    candidate_id_basis=id_basis,
                    file_hash=file_hash,
                    content_hash=content_hash,
                    extraction_source=extraction_source,
                    chunk_count=len(records),
                    dropped_sections=dropped_sections,
                    warnings=warnings,
                    dry_run_path=str(dump_path),
                )

            assert self._repository is not None
            if self._dense is None:
                self._dense = create_dense_embedder(
                    provider=self._settings.embeddings.provider,
                    model_name=self._settings.embeddings.dense_model,
                    dimension=self._settings.embeddings.dense_dimension,
                    batch_size=self._settings.embeddings.batch_size,
                )
            texts_to_embed = [r.embedding_text for r in records]
            dense_vecs = self._dense.embed_documents(texts_to_embed)
            sparse_vecs = self._sparse.embed_documents(texts_to_embed) if self._repository.enable_hybrid else None

            self._repository.delete_source_file(path.name)
            self._repository.delete_candidate(candidate_id)
            
            upserted = self._repository.upsert_chunks(
                records,
                dense_vecs,
                sparse_vecs,
                batch_size=self._settings.zilliz.upsert_batch_size,
            )

            resume_stored = False
            if self._resume_store is not None:
                try:
                    self._resume_store.upload_resume(
                        candidate_id=candidate_id,
                        source_file=path.name,
                        file_bytes=path.read_bytes(),
                        file_hash=file_hash,
                        content_hash=content_hash,
                        candidate_name=str(candidate_name) if candidate_name else None,
                        mime_type=guess_mime_type(path.name),
                    )
                    resume_stored = True
                except Exception as store_exc:
                    logger.warning("Failed to store raw resume '%s' in Supabase: %s", path.name, store_exc)
                    warnings.append(f"Supabase resume storage failed: {type(store_exc).__name__}.")

            return IngestionResult(
                source_file=path.name,
                status=status,
                candidate_id=candidate_id,
                candidate_id_basis=id_basis,
                file_hash=file_hash,
                content_hash=content_hash,
                extraction_source=extraction_source,
                chunk_count=upserted,
                dropped_sections=dropped_sections,
                warnings=warnings,
                resume_stored=resume_stored,
            )
        except Exception as exc:
            logger.exception("Failed to ingest %s", path.name)
            return IngestionResult(source_file=path.name, status="failed", error=f"{type(exc).__name__}: {exc}")

    def ingest_directory(
        self,
        input_dir: Path | None = None,
        *,
        force: bool = False,
        dry_run: bool = False,
        output_dir: Path | None = None,
        delay_seconds: float = 0.0,
    ) -> list[IngestionResult]:
        directory = input_dir or self._settings.ingestion.raw_resumes_dir
        if not directory.exists():
            raise FileNotFoundError(f"Resume directory not found: {directory}")

        files = sorted(
            p
            for p in directory.iterdir()
            if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in SUPPORTED_EXTENSIONS
        )
        results: list[IngestionResult] = []
        for idx, p in enumerate(files):
            if idx > 0 and delay_seconds > 0 and results[-1].status != "skipped":
                time.sleep(delay_seconds)
            results.append(self.ingest_file(p, force=force, dry_run=dry_run, output_dir=output_dir))

        if dry_run:
            target_dir = output_dir or self._settings.ingestion.processed_dir
            target_dir.mkdir(parents=True, exist_ok=True)
            (target_dir / "_summary.json").write_text(
                json.dumps([asdict(r) for r in results], indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
        return results