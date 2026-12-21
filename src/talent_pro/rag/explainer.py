from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from talent_pro.rag.jd_parser import _DEFAULT_JD_PARSER_PROMPT, _invoke_llm_json, _load_prompt
from talent_pro.rag.matcher import CandidateMatchRecord, MatchResult

logger = logging.getLogger(__name__)

Verdict = Literal["strong_fit", "good_fit", "partial_fit", "weak_fit"]
ExplanationSource = Literal["llm", "heuristic_fallback"]

_PROMPT_PATH = Path(__file__).resolve().parents[3] / "configs" / "prompts" / "candidate_ranker.txt"

_DEFAULT_RANKER_PROMPT = (
    "Evaluate each candidate against the job description using only the provided metadata and excerpts. "
    "Return ONLY valid JSON with key 'evaluations'."
)

_EXPLAIN_FALLBACK_WARNING = "Falling back to heuristic evaluation due to LLM issues."

_ALLOWED_VERDICTS: frozenset[str] = frozenset({"strong_fit", "good_fit", "partial_fit", "weak_fit"})


@dataclass(frozen=True)
class EvidenceCitation:
    chunk_id: str
    section_type: str
    quote: str
    relevance: str


@dataclass(frozen=True)
class CandidateEvaluation:
    candidate_id: str
    candidate_name: str | None
    source_file: str | None
    fit_score: int
    verdict: Verdict
    match_score: float
    retrieval_score: float
    years_experience: float | None
    seniority_level: str
    location_display: str | None
    matched_required: tuple[str, ...]
    missing_required: tuple[str, ...]
    matched_nice_to_have: tuple[str, ...]
    summary: str
    strengths: tuple[str, ...]
    gaps: tuple[str, ...]
    evidence: tuple[EvidenceCitation, ...]
    explanation_source: ExplanationSource


@dataclass(frozen=True)
class RankedCandidateReport:
    role_title: str | None
    applied_stage: str
    relaxed_fields: tuple[str, ...]
    explanation_source: ExplanationSource
    evaluations: tuple[CandidateEvaluation, ...]
    warnings: tuple[str, ...] = ()


def _verdict_for_score(score: int) -> Verdict:
    if score >= 75:
        return "strong_fit"
    if score >= 55:
        return "good_fit"
    if score >= 35:
        return "partial_fit"
    return "weak_fit"


def _clamp_score(raw: Any, fallback: int) -> int:
    try:
        val = int(round(float(raw)))
    except (TypeError, ValueError):
        return fallback
    return max(0, min(100, val))


def _str_list(raw: Any, *, max_items: int = 4) -> tuple[str, ...]:
    if not isinstance(raw, list):
        return ()
    out: list[str] = []
    for item in raw:
        text = re.sub(r"\s+", " ", str(item).strip())
        if text:
            out.append(text)
        if len(out) >= max_items:
            break
    return tuple(out)


def _heuristic_evaluation(record: CandidateMatchRecord, jd_min_years: float | None) -> CandidateEvaluation:
    c = record.candidate
    no_structured_skills = record.required_coverage is None and record.nice_to_have_coverage is None
    if no_structured_skills:
        # Without parsed JD skills, relative retrieval normalization alone must not yield a "strong fit".
        fit_score = max(0, min(60, int(round(record.match_score * 60))))
    else:
        fit_score = max(0, min(100, int(round(record.match_score * 100))))
    verdict = _verdict_for_score(fit_score)

    strengths: list[str] = []
    if record.matched_required:
        strengths.append(f"Matched required skills: {', '.join(record.matched_required)}.")
    if record.matched_nice_to_have:
        strengths.append(f"Matched preferred skills: {', '.join(record.matched_nice_to_have)}.")
    if record.meets_years_requirement is True and c.years_experience is not None:
        strengths.append(f"Experience ({round(c.years_experience, 2)} yrs) meets minimum ({jd_min_years} yrs).")
    if not strengths:
        strengths.append(f"Semantic/lexical match across sections: {', '.join(c.matched_sections)}.")

    gaps: list[str] = []
    if no_structured_skills:
        gaps.append("No structured skills were extracted from the JD; score reflects semantic/keyword similarity only.")
    if record.missing_required:
        gaps.append(f"Missing required skills: {', '.join(record.missing_required)}.")
    if record.meets_years_requirement is False and record.years_gap is not None:
        gaps.append(f"Estimated {record.years_gap} yrs below minimum requirement ({jd_min_years} yrs).")
    elif jd_min_years is not None and not c.has_years_experience:
        gaps.append(f"Total years of experience not confirmed against {jd_min_years} yr requirement.")
    if record.relaxed_fields:
        gaps.append(f"Surfaced after relaxing: {', '.join(record.relaxed_fields)}.")

    evidence = tuple(
        EvidenceCitation(
            chunk_id=chunk.chunk_id,
            section_type=chunk.section_type,
            quote=re.sub(r"\s+", " ", chunk.text).strip()[:180],
            relevance=f"Top retrieved {chunk.section_type} excerpt (score={round(chunk.weighted_score, 4)}).",
        )
        for chunk in c.matched_chunks[:2]
    )

    name = c.candidate_name or c.source_file or c.candidate_id[:8]
    summary = (
        f"{name} scores {fit_score}/100 ({verdict.replace('_', ' ')}) with "
        f"{len(record.matched_required)} required skill match(es)"
        + (f" and {round(c.years_experience, 2)} yrs experience." if c.years_experience is not None else ".")
    )

    return CandidateEvaluation(
        candidate_id=c.candidate_id,
        candidate_name=c.candidate_name,
        source_file=c.source_file,
        fit_score=fit_score,
        verdict=verdict,
        match_score=record.match_score,
        retrieval_score=record.retrieval_score,
        years_experience=round(c.years_experience, 2) if c.years_experience is not None else None,
        seniority_level=c.seniority_level,
        location_display=c.location_display,
        matched_required=record.matched_required,
        missing_required=record.missing_required,
        matched_nice_to_have=record.matched_nice_to_have,
        summary=summary,
        strengths=tuple(strengths[:4]),
        gaps=tuple(gaps[:4]),
        evidence=evidence,
        explanation_source="heuristic_fallback",
    )

_RANKER_MAX_CHUNKS = 3
_RANKER_MAX_CHUNK_CHARS = 500
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def _excerpt_sentences(
    text: str,
    *,
    max_sentences: int = 5,
    max_chars: int = _RANKER_MAX_CHUNK_CHARS,
) -> list[str]:
    collapsed = re.sub(r"\s+", " ", text).strip()
    if not collapsed:
        return []
    parts = [p.strip() for p in _SENTENCE_SPLIT_RE.split(collapsed) if p.strip()]
    out: list[str] = []
    used = 0
    for part in parts:
        remaining = max_chars - used
        if len(out) >= max_sentences or (remaining < 40 and out):
            break
        if len(part) <= remaining:
            snippet = part
        else:
            cut = part[:remaining]
            space = cut.rfind(" ")
            snippet = (cut[:space] if space > int(remaining * 0.6) else cut).rstrip()
        if snippet:
            out.append(snippet)
            used += len(snippet)
    return out

def _build_ranker_payload(
    match_result: MatchResult,
    *,
    max_chunks: int = _RANKER_MAX_CHUNKS,
    max_chunk_chars: int = _RANKER_MAX_CHUNK_CHARS,
) -> str:
    jd = match_result.jd
    candidates_block = []
    for rec in match_result.matches:
        c = rec.candidate
        candidates_block.append(
            {
                "candidate_id": c.candidate_id,
                "candidate_name": c.candidate_name,
                "years_experience": round(c.years_experience, 2) if c.years_experience is not None else None,
                "seniority_level": c.seniority_level,
                "location": c.location_display,
                "matched_required_skills": list(rec.matched_required),
                "missing_required_skills": list(rec.missing_required),
                "matched_nice_to_have_skills": list(rec.matched_nice_to_have),
                "retrieval_score": rec.retrieval_score,
                "deterministic_match_score": rec.match_score,
                "relaxed_fields": list(rec.relaxed_fields),
                "excerpts": [
                    {
                        "chunk_id": ch.chunk_id,
                        "section_type": ch.section_type,
                        "sentences": [
                            {"index": idx, "text": sent}
                            for idx, sent in enumerate(
                                _excerpt_sentences(ch.text, max_chars=max_chunk_chars)
                            )
                        ],
                    }
                    for ch in c.matched_chunks[:max_chunks]
                ],
            }
        )

    payload = {
        "job_description": {
            "role_title": jd.role_title,
            "required_skills": list(jd.required_skills_display),
            "nice_to_have_skills": list(jd.nice_to_have_skills_display),
            "seniority_levels": list(jd.seniority_levels),
            "min_years_experience": jd.min_years_experience,
            "location": jd.location_display,
            "remote_allowed": jd.remote_allowed,
        },
        "retrieval_stage": match_result.applied_stage,
        "candidates": candidates_block,
    }
    return json.dumps(payload, indent=2, ensure_ascii=False)


class CandidateExplainer:
    """Produces grounded fit scores, strengths, gaps, and verified chunk citations for matched candidates."""

    def __init__(
        self,
        *,
        llm_client: Any = None,
        prompt_path: Path | None = None,
        max_citations_per_chunk: int = 1,
    ) -> None:
        if max_citations_per_chunk < 1:
            raise ValueError("max_citations_per_chunk must be >= 1.")
        self._llm_client = llm_client
        self._prompt_path = prompt_path or _PROMPT_PATH
        self._max_citations_per_chunk = max_citations_per_chunk

    def explain(
        self,
        match_result: MatchResult,
        *,
        llm_client: Any = None,
        allow_heuristic_fallback: bool = True,
    ) -> RankedCandidateReport:
        if not match_result.matches:
            return RankedCandidateReport(
                role_title=match_result.jd.role_title,
                applied_stage=match_result.applied_stage,
                relaxed_fields=match_result.relaxed_fields,
                explanation_source="heuristic_fallback",
                evaluations=(),
            )

        client = llm_client if llm_client is not None else self._llm_client
        jd_min_y = match_result.jd.min_years_experience

        if client is None:
            if not allow_heuristic_fallback:
                raise ValueError("llm_client is required when allow_heuristic_fallback=False.")
            evals = [_heuristic_evaluation(rec, jd_min_y) for rec in match_result.matches]
            evals.sort(key=lambda e: (-e.fit_score, -e.match_score, e.candidate_id))
            return RankedCandidateReport(
                role_title=match_result.jd.role_title,
                applied_stage=match_result.applied_stage,
                relaxed_fields=match_result.relaxed_fields,
                explanation_source="heuristic_fallback",
                evaluations=tuple(evals),
            )

        system_prompt = _load_prompt(self._prompt_path, _DEFAULT_RANKER_PROMPT)
        user_prompt = _build_ranker_payload(match_result)

        try:
            data = _invoke_llm_json(client, system_prompt=system_prompt, user_prompt=user_prompt)
        except Exception as exc:
            logger.warning("Candidate explanation LLM failed (%s); using heuristic fallback.", exc)
            if not allow_heuristic_fallback:
                raise
            evals = [_heuristic_evaluation(rec, jd_min_y) for rec in match_result.matches]
            evals.sort(key=lambda e: (-e.fit_score, -e.match_score, e.candidate_id))
            return RankedCandidateReport(
                role_title=match_result.jd.role_title,
                applied_stage=match_result.applied_stage,
                relaxed_fields=match_result.relaxed_fields,
                explanation_source="heuristic_fallback",
                evaluations=tuple(evals),
                warnings=(_EXPLAIN_FALLBACK_WARNING,),
            )

        by_id = {rec.candidate.candidate_id: rec for rec in match_result.matches}
        raw_evals = data.get("evaluations")
        warnings: list[str] = []
        evaluations: list[CandidateEvaluation] = []
        seen_ids: set[str] = set()

        if isinstance(raw_evals, list):
            for entry in raw_evals:
                if not isinstance(entry, dict):
                    continue
                cand_id = str(entry.get("candidate_id") or "").strip()
                if cand_id not in by_id or cand_id in seen_ids:
                    if cand_id and cand_id not in by_id:
                        logger.debug("Dropped unknown candidate_id=%r from LLM explanation output.", cand_id)
                    continue
                seen_ids.add(cand_id)
                rec = by_id[cand_id]
                c = rec.candidate
                fallback_score = int(round(rec.match_score * 100))
                fit_score = _clamp_score(entry.get("fit_score"), fallback_score)

                raw_verdict = str(entry.get("verdict") or "").strip().lower()
                verdict: Verdict = raw_verdict if raw_verdict in _ALLOWED_VERDICTS else _verdict_for_score(fit_score)  # type: ignore[assignment]

                valid_chunks = {ch.chunk_id: ch for ch in c.matched_chunks}
                verified_evidence: list[EvidenceCitation] = []
                chunk_counts: dict[str, int] = {}  
                raw_ev = entry.get("evidence")
                if isinstance(raw_ev, list):
                    for ev in raw_ev:
                        if not isinstance(ev, dict):
                            continue
                        chunk_id = str(ev.get("chunk_id") or "").strip()
                        if chunk_id not in valid_chunks:
                            continue
                        if chunk_counts.get(chunk_id, 0) >= self._max_citations_per_chunk:  
                            continue
                        chunk = valid_chunks[chunk_id]
                        raw_idx = ev.get("sentence_index")
                        if isinstance(raw_idx, str) and raw_idx.strip().isdigit():
                            raw_idx = int(raw_idx.strip())
                        sents = _excerpt_sentences(chunk.text, max_chars=_RANKER_MAX_CHUNK_CHARS)
                        if (
                            isinstance(raw_idx, int)
                            and not isinstance(raw_idx, bool)
                            and 0 <= raw_idx < len(sents)
                        ):
                            quote = sents[raw_idx][:180]
                        elif ev.get("quote"):
                            quote = re.sub(r"\s+", " ", str(ev["quote"])).strip()[:180]
                        elif sents:
                            quote = sents[0][:180]
                        else:
                            quote = re.sub(r"\s+", " ", chunk.text).strip()[:180]
                        relevance = re.sub(r"\s+", " ", str(ev.get("relevance") or "")).strip()
                        verified_evidence.append(
                            EvidenceCitation(
                                chunk_id=chunk_id,
                                section_type=chunk.section_type,
                                quote=quote,
                                relevance=relevance,
                            )
                        )
                        chunk_counts[chunk_id] = chunk_counts.get(chunk_id, 0) + 1  
                        if len(verified_evidence) >= 3:
                            break

                summary = re.sub(r"\s+", " ", str(entry.get("summary") or "")).strip()
                if not summary:
                    summary = _heuristic_evaluation(rec, jd_min_y).summary

                evaluations.append(
                    CandidateEvaluation(
                        candidate_id=c.candidate_id,
                        candidate_name=c.candidate_name,
                        source_file=c.source_file,
                        fit_score=fit_score,
                        verdict=verdict,
                        match_score=rec.match_score,
                        retrieval_score=rec.retrieval_score,
                        years_experience=round(c.years_experience, 2) if c.years_experience is not None else None,
                        seniority_level=c.seniority_level,
                        location_display=c.location_display,
                        matched_required=rec.matched_required,
                        missing_required=rec.missing_required,
                        matched_nice_to_have=rec.matched_nice_to_have,
                        summary=summary,
                        strengths=_str_list(entry.get("strengths")),
                        gaps=_str_list(entry.get("gaps")),
                        evidence=tuple(verified_evidence),
                        explanation_source="llm",
                    )
                )

        for cand_id, rec in by_id.items():
            if cand_id not in seen_ids:
                logger.info(
                    "Backfilled heuristic evaluation for candidate_id=%s (%s) omitted by LLM.",
                    cand_id[:8],
                    rec.candidate.candidate_name or rec.candidate.source_file or "unknown",
                )
                evaluations.append(_heuristic_evaluation(rec, jd_min_y))

        evaluations.sort(
            key=lambda e: (
                e.explanation_source != "llm",
                -e.fit_score,
                -e.match_score,
                e.candidate_id,
            )
        )
        source: ExplanationSource = (
            "llm" if any(e.explanation_source == "llm" for e in evaluations) else "heuristic_fallback"
        )
        if source == "heuristic_fallback" and _EXPLAIN_FALLBACK_WARNING not in warnings:
            warnings.append(_EXPLAIN_FALLBACK_WARNING)
        return RankedCandidateReport(
            role_title=match_result.jd.role_title,
            applied_stage=match_result.applied_stage,
            relaxed_fields=match_result.relaxed_fields,
            explanation_source=source,
            evaluations=tuple(evaluations),
            warnings=tuple(warnings),
        )