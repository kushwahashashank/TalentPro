"""Job description parsing, hybrid matching, and grounded candidate ranking."""

from __future__ import annotations

import logging
import time
from typing import Any

from fastapi import APIRouter, Depends

from talent_pro.api.deps import AppServices, get_services, resolve_llm_client
from talent_pro.rag.explainer import CandidateExplainer
from talent_pro.rag.jd_parser import parse_job_description, parse_job_description_heuristic
from talent_pro.rag.matcher import JobMatcher
from talent_pro.rag.scope import check_query_scope
from talent_pro.schemas import (
    CandidateEvaluationSchema,
    EvidenceCitationSchema,
    MatchRequest,
    MatchResponse,
    ParsedJobSummarySchema,
)

router = APIRouter(tags=["matching"])
logger = logging.getLogger(__name__)


@router.post("/match", response_model=MatchResponse)
def match_candidates(
    payload: MatchRequest,
    services: AppServices = Depends(get_services),
) -> MatchResponse:
    started = time.perf_counter()
    warnings: list[str] = []

    effective_provider = "heuristic" if payload.heuristic_only else payload.provider
    llm_client = resolve_llm_client(effective_provider, warnings)

    scope = check_query_scope(payload.jd_text, llm_client=llm_client)
    if not scope.in_scope:
        elapsed_ms = round((time.perf_counter() - started) * 1000, 1)
        return MatchResponse(
            parsed_jd=ParsedJobSummarySchema(parse_source=f"scope_guard:{scope.source}"),
            applied_stage="out_of_scope",
            relaxed_fields=[],
            explanation_source="scope_guard",
            evaluations=[],
            warnings=warnings,
            latency_ms=elapsed_ms,
            in_scope=False,
            scope_message=scope.message,
            capabilities=list(scope.capabilities),
        )

    if llm_client is None:
        jd = parse_job_description_heuristic(payload.jd_text)
    else:
        # Verify kwargs against parse_job_description signature from Step 0.
        jd = parse_job_description(
            payload.jd_text,
            llm_client=llm_client,
            allow_heuristic_fallback=True,
        )
        warnings.extend(jd.warnings)

    matcher = JobMatcher(services.retriever)
    match_kwargs: dict[str, Any] = {"top_k": payload.top_k}
    if not payload.allow_relaxation:
        # Verify whether JobMatcher.match accepts allow_relaxation from Step 0.
        match_kwargs["allow_relaxation"] = False

    with services.embed_lock:
        match_result = matcher.match(jd, **match_kwargs)

    explainer = CandidateExplainer(llm_client=llm_client, max_citations_per_chunk=1)
    report = explainer.explain(match_result, allow_heuristic_fallback=True)
    for w in report.warnings:
        if w not in warnings:
            warnings.append(w)

    parsed_summary = ParsedJobSummarySchema(
        role_title=jd.role_title,
        required_skills=list(jd.required_skills_display),
        nice_to_have_skills=list(jd.nice_to_have_skills_display),
        seniority_levels=list(jd.seniority_levels),
        min_years_experience=jd.min_years_experience,
        max_years_experience=jd.max_years_experience,
        location_display=jd.location_display,
        remote_allowed=bool(jd.remote_allowed),
        parse_source=str(getattr(jd, "parse_source", None) or getattr(jd, "source", "unknown")),
    )

    stored_ids: set[str] = set()
    resume_store = getattr(services, "resume_store", None)
    if resume_store is not None and report.evaluations:
        try:
            stored_ids = resume_store.list_stored_candidate_ids(
                [ev.candidate_id for ev in report.evaluations]
            )
        except Exception as exc:
            logger.warning("Failed to check stored resume files in Supabase: %s", exc)

    evaluations = [
        CandidateEvaluationSchema(
            candidate_id=ev.candidate_id,
            candidate_name=ev.candidate_name,
            source_file=ev.source_file,
            fit_score=ev.fit_score,
            verdict=ev.verdict,
            match_score=ev.match_score,
            retrieval_score=ev.retrieval_score,
            years_experience=ev.years_experience,
            seniority_level=ev.seniority_level,
            location_display=ev.location_display,
            matched_required=list(ev.matched_required),
            missing_required=list(ev.missing_required),
            matched_nice_to_have=list(ev.matched_nice_to_have),
            summary=ev.summary,
            strengths=list(ev.strengths),
            gaps=list(ev.gaps),
            evidence=[
                EvidenceCitationSchema(
                    chunk_id=c.chunk_id,
                    section_type=c.section_type,
                    quote=c.quote,
                    relevance=c.relevance,
                )
                for c in ev.evidence
            ],
            explanation_source=ev.explanation_source,
            has_resume_file=ev.candidate_id in stored_ids,
        )
        for ev in report.evaluations
    ]

    elapsed_ms = round((time.perf_counter() - started) * 1000, 1)
    return MatchResponse(
        parsed_jd=parsed_summary,
        applied_stage=report.applied_stage,
        relaxed_fields=list(report.relaxed_fields),
        explanation_source=report.explanation_source,
        evaluations=evaluations,
        warnings=warnings,
        latency_ms=elapsed_ms,
    )