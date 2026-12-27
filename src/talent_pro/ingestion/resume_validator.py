"""Document gate verifying that an uploaded file is a candidate resume before ingestion."""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

from talent_pro.ingestion.chunker import split_into_sections
from talent_pro.ingestion.metadata_extractor import (
    ClientEntry,
    FallbackJsonLLMClient,
    JsonLLMClient,
    _extract_contact_heuristics,
    _format_failure_reason,
    _normalize_client_chain,
    _parse_json_object,
)
from talent_pro.rag.jd_parser import _invoke_llm_json
from talent_pro.skills import extract_skills_from_text

logger = logging.getLogger(__name__)

ValidationSource = Literal["heuristic", "llm"]

_MIN_WORDS = 20
_MIN_CHARS = 100
_MAX_CLASSIFIER_CHARS = 4_500

_CORE_RESUME_SECTIONS: frozenset[str] = frozenset(
    {"summary", "skills", "experience", "projects", "education", "certifications"}
)

_DATE_RANGE_RE = re.compile(
    r"\b(?:"
    r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?\s+\d{4}"
    r"|\d{1,2}/\d{4}"
    r"|(?:19|20)\d{2}"
    r")\s*(?:-|–|—|to)\s*(?:"
    r"present|current|now|ongoing"
    r"|(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?\s+\d{4}"
    r"|\d{1,2}/\d{4}"
    r"|(?:19|20)\d{2}"
    r")\b",
    re.IGNORECASE,
)

_EDUCATION_CUE_RE = re.compile(
    r"\b(?:"
    r"b\.?\s?tech|m\.?\s?tech|b\.?\s?e\.?|m\.?\s?e\.?|b\.?\s?s\.?|m\.?\s?s\.?|"
    r"b\.?\s?sc\.?|m\.?\s?sc\.?|b\.?\s?c\.?\s?a\.?|m\.?\s?c\.?\s?a\.?|mba|ph\.?\s?d\.?|"
    r"bachelor(?:'s)?|master(?:'s)?|doctorate|diploma|"
    r"university|institute\s+of\s+technology|cgpa|gpa"
    r")\b",
    re.IGNORECASE,
)

_JD_CUE_RE = re.compile(
    r"\b(?:"
    r"job\s+description|about\s+the\s+role|about\s+this\s+role|role\s+overview|"
    r"what\s+you(?:'ll|\s+will)\s+(?:do|bring)|key\s+responsibilities|"
    r"required\s+qualifications|preferred\s+qualifications|"
    r"must[\s-]+have\s+(?:skills|requirements)|nice[\s-]+to[\s-]+have|"
    r"we\s+are\s+(?:looking|hiring|seeking)|we['’]re\s+(?:looking|hiring|seeking)|"
    r"the\s+ideal\s+candidate|equal\s+opportunity\s+employer|"
    r"salary\s+range|compensation\s+range|apply\s+now|how\s+to\s+apply|"
    r"reports\s+to\s*:|job\s+type\s*:|workplace\s+type\s*:"
    r")\b",
    re.IGNORECASE,
)

_NON_RESUME_CUE_RE = re.compile(
    r"\b(?:"
    r"invoice\s*(?:#|no\.?|number)|bill\s+to|ship\s+to|subtotal|amount\s+due|total\s+due|"
    r"purchase\s+order|payment\s+terms|tax\s+invoice|"
    r"terms\s+and\s+conditions|privacy\s+policy|governing\s+law|hereby\s+agrees|"
    r"table\s+of\s+contents|chapter\s+\d+"
    r")\b",
    re.IGNORECASE,
)

_CODE_LINE_RE = re.compile(
    r"^\s*(?:"
    r"import\s+[A-Za-z0-9_.]+|from\s+[A-Za-z0-9_.]+\s+import|"
    r"def\s+[A-Za-z_]\w*\s*\(|class\s+[A-Za-z_]\w*\s*[:(]|"
    r"(?:export\s+)?(?:async\s+)?function\s+[A-Za-z_]\w*\s*\(|"
    r"(?:const|let|var)\s+[A-Za-z_]\w*\s*=|"
    r"package\s+[A-Za-z0-9_.]+;|#include\s*<|"
    r"SELECT\s+.+\s+FROM\s+|CREATE\s+TABLE\s+"
    r")",
    re.MULTILINE,
)

_CLASSIFIER_SYSTEM_PROMPT = (
    "You are a strict document gatekeeper for TalentPro, a candidate resume database. "
    "Determine whether the provided document text is an individual candidate's resume or CV. "
    "Return is_resume=false for job descriptions, standalone cover letters, invoices, receipts, "
    "contracts, articles, essays, books, source code, logs, or arbitrary notes. "
    'Return ONLY valid JSON: {"is_resume": boolean, "document_type": string, "reason": string}.'
)


@dataclass(frozen=True)
class ResumeValidationResult:
    """Outcome of checking whether an uploaded document is a resume."""

    is_resume: bool
    document_type: str
    reason: str
    source: ValidationSource


def _looks_like_code(text: str) -> bool:
    lines = [line for line in text.splitlines() if line.strip()]
    if not lines:
        return False
    code_hits = len(_CODE_LINE_RE.findall(text))
    brace_lines = sum(1 for line in lines if line.rstrip().endswith(("{", "}", ";")))
    return code_hits >= 3 or (len(lines) >= 6 and brace_lines / len(lines) >= 0.4)


def _bound_excerpt(text: str, max_chars: int = _MAX_CLASSIFIER_CHARS) -> str:
    if len(text) <= max_chars:
        return text
    head_len = int(max_chars * 0.7)
    tail_len = max_chars - head_len - 32
    return f"{text[:head_len]}\n\n[...middle truncated...]\n\n{text[-tail_len:]}"


def _classify_with_llm(
    text: str,
    llm_client: JsonLLMClient | FallbackJsonLLMClient | Sequence[ClientEntry],
) -> ResumeValidationResult | None:
    try:
        chain = _normalize_client_chain(llm_client)
    except TypeError:
        # Support test stubs exposing generate_json without strict protocol runtime match.
        chain = [("custom", llm_client)]  # type: ignore[list-item]

    if not chain:
        return None

    user_prompt = f"DOCUMENT TEXT:\n{_bound_excerpt(text)}"
    for label, client in chain:
        try:
            raw = _invoke_llm_json(
                client,
                system_prompt=_CLASSIFIER_SYSTEM_PROMPT,
                user_prompt=user_prompt,
            )
            data = _parse_json_object(raw)
            if "is_resume" not in data:
                raise ValueError("Missing 'is_resume' key in LLM classifier response.")
            is_resume = bool(data["is_resume"])
            doc_type = str(
                data.get("document_type") or ("resume" if is_resume else "non_resume")
            ).strip()
            reason = str(
                data.get("reason")
                or ("Classified as a resume." if is_resume else "Classified as a non-resume document.")
            ).strip()
            return ResumeValidationResult(
                is_resume=is_resume,
                document_type=doc_type,
                reason=reason,
                source="llm",
            )
        except Exception as exc:
            logger.warning(
                "Resume validation LLM call failed for %s (%s); trying next fallback.",
                label,
                _format_failure_reason(exc),
            )
    return None


def validate_is_resume(
    text: str,
    *,
    llm_client: JsonLLMClient | FallbackJsonLLMClient | Sequence[ClientEntry] | None = None,
) -> ResumeValidationResult:
    """Verify whether extracted document text represents a candidate resume/CV."""
    stripped = (text or "").strip()
    words = re.findall(r"\w+", stripped)
    if len(stripped) < _MIN_CHARS or len(words) < _MIN_WORDS:
        return ResumeValidationResult(
            is_resume=False,
            document_type="too_short",
            reason=(
                f"Document is too short to be a resume "
                f"({len(words)} words, minimum {_MIN_WORDS})."
            ),
            source="heuristic",
        )

    sections = {
        str(sec[0] if isinstance(sec, tuple) else sec.section)
        for sec in split_into_sections(stripped)
    }
    core_sections = sections & _CORE_RESUME_SECTIONS
    contacts = _extract_contact_heuristics(stripped)
    has_personal_contact = any(
        contacts.get(key) for key in ("email", "phone", "linkedin_url", "github_url")
    )
    has_date_range = bool(_DATE_RANGE_RE.search(stripped))
    has_education_cue = bool(_EDUCATION_CUE_RE.search(stripped))
    skills = extract_skills_from_text(stripped)
    jd_cue_count = len(_JD_CUE_RE.findall(stripped))
    non_resume_cue_count = len(_NON_RESUME_CUE_RE.findall(stripped))
    looks_like_code = _looks_like_code(stripped)

    # Fast-reject clear job descriptions (no personal contact or work timeline).
    if jd_cue_count >= 2 and not has_personal_contact and not has_date_range:
        return ResumeValidationResult(
            is_resume=False,
            document_type="job_description",
            reason="Document appears to be a job description rather than a candidate resume.",
            source="heuristic",
        )

    # Fast-reject clear invoices, legal/policy docs, or source code.
    if non_resume_cue_count >= 2 and not has_date_range and len(core_sections) <= 1:
        return ResumeValidationResult(
            is_resume=False,
            document_type="non_resume",
            reason="Document contains non-resume business/legal cues and lacks resume structure.",
            source="heuristic",
        )
    if looks_like_code and not has_personal_contact and not core_sections:
        return ResumeValidationResult(
            is_resume=False,
            document_type="source_code",
            reason="Document appears to be source code rather than a candidate resume.",
            source="heuristic",
        )

    # Fast-pass clear resumes without incurring an extra LLM call.
    if (
        len(core_sections) >= 2
        and (has_personal_contact or has_date_range)
        and jd_cue_count == 0
        and non_resume_cue_count == 0
        and not looks_like_code
    ):
        return ResumeValidationResult(
            is_resume=True,
            document_type="resume",
            reason=(
                f"Matched resume sections ({', '.join(sorted(core_sections))}) "
                "with contact/timeline signals."
            ),
            source="heuristic",
        )

    # Borderline documents: consult LLM when available.
    if llm_client is not None:
        llm_verdict = _classify_with_llm(stripped, llm_client)
        if llm_verdict is not None:
            return llm_verdict

    # Heuristic fallback for borderline cases.
    score = (
        min(len(core_sections), 4)
        + (2 if has_personal_contact else 0)
        + (2 if has_date_range else 0)
        + (1 if has_education_cue else 0)
        + (1 if len(skills) >= 3 else 0)
        - (3 * jd_cue_count)
        - (3 * non_resume_cue_count)
        - (3 if looks_like_code else 0)
    )
    has_anchor = bool(core_sections) or has_personal_contact or has_date_range
    is_resume = score >= 4 and has_anchor

    return ResumeValidationResult(
        is_resume=is_resume,
        document_type="resume" if is_resume else ("job_description" if jd_cue_count >= 1 else "non_resume"),
        reason=(
            f"Heuristic resume check {'passed' if is_resume else 'failed'} "
            f"(score={score}, sections={sorted(core_sections)})."
        ),
        source="heuristic",
    )


__all__ = [
    "ResumeValidationResult",
    "ValidationSource",
    "validate_is_resume",
]
