"""Shared Pydantic v2 API contracts for TalentPro."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

ProviderName = Literal["groq", "gemini", "ollama", "heuristic"]
Verdict = Literal["strong_fit", "good_fit", "partial_fit", "weak_fit"]


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    collection: str


class ReadyResponse(BaseModel):
    status: Literal["ready", "not_ready"]
    embedding_model: str
    collection: str
    indexed_chunks: int
    error: str | None = None


class EvidenceCitationSchema(BaseModel):
    chunk_id: str
    section_type: str
    quote: str
    relevance: str


class CandidateEvaluationSchema(BaseModel):
    candidate_id: str
    candidate_name: str | None = None
    source_file: str | None = None
    fit_score: int = Field(..., ge=0, le=100)
    verdict: Verdict
    match_score: float
    retrieval_score: float
    years_experience: float | None = None
    seniority_level: str
    location_display: str | None = None
    matched_required: list[str] = Field(default_factory=list)
    missing_required: list[str] = Field(default_factory=list)
    matched_nice_to_have: list[str] = Field(default_factory=list)
    summary: str
    strengths: list[str] = Field(default_factory=list)
    gaps: list[str] = Field(default_factory=list)
    evidence: list[EvidenceCitationSchema] = Field(default_factory=list)
    explanation_source: str
    has_resume_file: bool = False


class ParsedJobSummarySchema(BaseModel):
    role_title: str | None = None
    required_skills: list[str] = Field(default_factory=list)
    nice_to_have_skills: list[str] = Field(default_factory=list)
    seniority_levels: list[str] = Field(default_factory=list)
    min_years_experience: float | None = None
    max_years_experience: float | None = None
    location_display: str | None = None
    remote_allowed: bool = False
    parse_source: str = "unknown"


class MatchRequest(BaseModel):
    jd_text: str = Field(..., min_length=2, max_length=20_000)
    top_k: int = Field(default=5, ge=1, le=20)
    allow_relaxation: bool = True
    provider: ProviderName = "groq"
    heuristic_only: bool = False


class MatchResponse(BaseModel):
    parsed_jd: ParsedJobSummarySchema
    applied_stage: str
    relaxed_fields: list[str] = Field(default_factory=list)
    explanation_source: str
    evaluations: list[CandidateEvaluationSchema] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    latency_ms: float
    in_scope: bool = True
    scope_message: str | None = None
    capabilities: list[str] = Field(default_factory=list)


class CandidateSummarySchema(BaseModel):
    candidate_id: str
    candidate_name: str | None = None
    source_file: str | None = None
    email: str | None = None
    location_display: str | None = None
    seniority_level: str = "unknown"
    years_experience: float | None = None
    has_years_experience: bool = False
    skills: list[str] = Field(default_factory=list)
    skills_display: list[str] = Field(default_factory=list)
    extraction_source: str | None = None
    chunk_count: int = 0
    has_resume_file: bool = False


class CandidatesListResponse(BaseModel):
    total_candidates: int
    total_chunks: int
    candidates: list[CandidateSummarySchema] = Field(default_factory=list)


class IngestResultSchema(BaseModel):
    source_file: str
    status: str
    candidate_id: str | None = None
    candidate_id_basis: str | None = None
    extraction_source: str | None = None
    chunk_count: int = 0
    has_resume_file: bool = False
    dropped_sections: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    reason: str | None = None
    error: str | None = None
    resume_stored: bool = False


class DeleteCandidateResponse(BaseModel):
    candidate_id: str
    deleted: bool


class ResumeDownloadResponse(BaseModel):
    candidate_id: str
    source_file: str
    mime_type: str | None = None
    download_url: str
    expires_in: int


class ResumePreviewResponse(BaseModel):
    candidate_id: str
    candidate_name: str | None = None
    source_file: str | None = None
    mime_type: str | None = None
    size_bytes: int | None = None
    text: str
    source: str = "supabase"


class ResumeOriginalPreviewResponse(BaseModel):
    candidate_id: str
    source_file: str | None = None
    mime_type: str | None = None
    size_bytes: int | None = None
    render_mode: Literal["pdf_images", "html", "text"]
    pages: list[str] = Field(default_factory=list)
    html: str | None = None
    text: str | None = None
    page_count: int = 1
    truncated: bool = False