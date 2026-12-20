"""Scope guard ensuring TalentPro only answers talent-matching and resume-evaluation requests."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Any, Literal

from talent_pro.rag.jd_parser import _invoke_llm_json
from talent_pro.skills import extract_skills_from_text

logger = logging.getLogger(__name__)

ScopeSource = Literal["heuristic", "llm"]

OUT_OF_SCOPE_MESSAGE = (
    "This request is not in my scope. TalentPro only responds within the project context "
    "of finding talent, parsing job descriptions, and matching or evaluating candidate resumes."
)

PROJECT_CAPABILITIES: tuple[str, ...] = (
    "Parse job descriptions to extract required skills, nice-to-have skills, seniority, years of experience, and location.",
    "Search and rank indexed candidate resumes using hybrid dense + sparse retrieval.",
    "Match candidates across skill synonyms and abbreviations (e.g., ReactJS / React JS, k8s / Kubernetes, Postgres / PostgreSQL).",
    "Explain candidate fit scores, strengths, gaps, and grounded resume evidence citations.",
    "Ingest, list, inspect, and delete candidate resumes in the TalentPro candidate pool.",
)

_SCOPE_SYSTEM_PROMPT = (
    "You are a strict scope classifier for TalentPro, a technical recruiting and resume-matching RAG system. "
    "Decide if the user input is IN SCOPE (a job description, role/skill search, or request to find, filter, "
    "rank, or evaluate candidates/resumes) or OUT OF SCOPE (greetings, chit-chat, weather, jokes, general "
    "knowledge, coding tutorials, debugging help, or any unrelated request). "
    'Return ONLY valid JSON: {"in_scope": boolean, "reason": string}.'
)

_SMALL_TALK_RE = re.compile(
    r"^\s*(?:"
    r"hi|hello|hey(?:\s+there)?|yo|hiya|greetings|"
    r"good\s+(?:morning|afternoon|evening|night)|"
    r"how\s+(?:are|r)\s+(?:you|u)(?:\s+(?:doing|today))?|"
    r"how(?:'s|\s+is)\s+(?:it\s+going|everything|life)|"
    r"what(?:'s|\s+is)\s+up|sup|"
    r"who\s+are\s+you|what\s+are\s+you|what(?:'s|\s+is)\s+your\s+name|"
    r"what\s+can\s+you\s+do|help|menu|"
    r"thanks?(?:\s+you)?|thank\s+you|ok(?:ay)?|cool|nice|bye|goodbye|see\s+ya"
    r")[!?.~\s]*$",
    re.IGNORECASE,
)

_HIRING_INTENT_RE = re.compile(
    r"\b(?:"
    r"developer|developers|dev|engineer|engineers|architect|architects|programmer|programmers|"
    r"analyst|analysts|scientist|scientists|designer|designers|manager|managers|director|directors|"
    r"lead|tech\s+lead|team\s+lead|specialist|consultant|intern|internship|fresher|sde|swe|qa|tester|"
    r"frontend|front[\s-]?end|backend|back[\s-]?end|fullstack|full[\s-]?stack|devops|mlops|ai\s+ops|"
    r"candidate|candidates|resume|resumes|cv|cvs|talent|applicant|applicants|shortlist|"
    r"hire|hiring|recruit|recruiting|recruitment|staffing|"
    r"job\s+description|jd|role|position|opening|vacancy|"
    r"requirements|required\s+skills|nice\s+to\s+have|preferred\s+skills|qualifications|responsibilities|"
    r"looking\s+for|seeking|need\s+(?:a|an|someone)|find\s+(?:me\s+)?(?:a|an|candidates?|resumes?|devs?|engineers?)|"
    r"years?\s+(?:of\s+)?experience|yrs?\s+experience|yoe|"
    r"remote\s+allowed|hybrid|on[\s-]?site|onsite"
    r")\b",
    re.IGNORECASE,
)

_JD_STRUCTURE_RE = re.compile(
    r"(?:^\s*(?:location|job\s+title|role|title|position|requirements|nice\s+to\s+have)\s*[:\-])"
    r"|(?:\b\d+\s*\+?\s*(?:years?|yrs?)\b)"
    r"|(?:\b(?:senior|sr\.?|mid[\s-]?level|junior|jr\.?|staff|principal)\b)",
    re.IGNORECASE | re.MULTILINE,
)

_NON_RECRUITING_QA_RE = re.compile(
    r"(?:^\s*(?:how\s+(?:do\s+i|to|can\s+i|does|is|are)|what\s+(?:is|are|was|were)|"
    r"why\s+(?:is|are|does|do)|who\s+(?:is|was|invented|won|created)|"
    r"when\s+(?:is|was|did)|where\s+is|"
    r"explain|tell\s+me\s+(?:a\s+)?(?:joke|story|fact|about)|"
    r"write\s+(?:(?:a|an|me)\s+)?(?:\w+\s+){0,2}(?:poem|story|essay|song|code|script|function|program|query|sql|letter|email)\b|"
    r"solve|calculate|compute|translate|summarize|debug|fix\s+(?:this|my))\b)"
    r"|(?:\b(?:capital\s+of|weather\s+in|recipe\s+for|tell\s+a\s+joke|meaning\s+of\s+life)\b)",
    re.IGNORECASE,
)

_STRICT_HIRING_ENTITY_RE = re.compile(
    r"\b(?:candidate|candidates|resume|resumes|cv|cvs|talent|applicant|applicants|"
    r"hire|hiring|recruit|recruiting|job\s+description|looking\s+for|shortlist|"
    r"developer|engineer|architect|analyst|scientist|intern)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ScopeCheckResult:
    in_scope: bool
    reason: str
    source: ScopeSource
    message: str | None = None
    capabilities: tuple[str, ...] = ()


def _out_of_scope(reason: str, *, source: ScopeSource) -> ScopeCheckResult:
    return ScopeCheckResult(
        in_scope=False,
        reason=reason,
        source=source,
        message=OUT_OF_SCOPE_MESSAGE,
        capabilities=PROJECT_CAPABILITIES,
    )


def check_query_scope(query_text: str, *, llm_client: Any = None) -> ScopeCheckResult:
    """Validate whether input is a talent-matching / JD query before running retrieval."""
    cleaned = query_text.strip()
    if not cleaned:
        return _out_of_scope("empty_query", source="heuristic")

    skills = extract_skills_from_text(cleaned)
    has_hiring_intent = bool(_HIRING_INTENT_RE.search(cleaned))
    has_jd_structure = bool(_JD_STRUCTURE_RE.search(cleaned))
    has_strict_hiring_entity = bool(_STRICT_HIRING_ENTITY_RE.search(cleaned))
    looks_like_qa = bool(_NON_RECRUITING_QA_RE.search(cleaned))

    # Fast-reject clear greetings / chit-chat / capability questions.
    if _SMALL_TALK_RE.match(cleaned) and not skills and not has_hiring_intent:
        return _out_of_scope("small_talk_or_greeting", source="heuristic")

    # Fast-pass clear JDs, hiring queries, and skill-driven talent searches.
    if (has_hiring_intent or has_jd_structure) and not (looks_like_qa and not has_strict_hiring_entity):
        return ScopeCheckResult(in_scope=True, reason="hiring_or_jd_intent", source="heuristic")

    # Pure skill lists or concise skill queries (e.g. "React JS", "Elixir, Haskell").
    if skills and not looks_like_qa:
        word_count = len(re.findall(r"\w+", cleaned))
        if word_count <= 12 or len(skills) >= 2:
            return ScopeCheckResult(in_scope=True, reason="skill_search_query", source="heuristic")

    # Ambiguous or off-topic prompt: consult LLM when available.
    if llm_client is not None:
        try:
            data = _invoke_llm_json(
                llm_client,
                system_prompt=_SCOPE_SYSTEM_PROMPT,
                user_prompt=f"User input:\n{cleaned}",
            )
            in_scope = bool(data.get("in_scope"))
            reason = str(data.get("reason") or ("llm_in_scope" if in_scope else "llm_out_of_scope")).strip()
            if in_scope:
                return ScopeCheckResult(in_scope=True, reason=reason, source="llm")
            return _out_of_scope(reason, source="llm")
        except Exception as exc:
            logger.warning("Scope LLM check failed (%s); falling back to heuristics.", exc)

    # Heuristic fallback when no LLM is available or LLM fails.
    if looks_like_qa and not has_strict_hiring_entity:
        return _out_of_scope("general_qa_or_tutorial_prompt", source="heuristic")

    return _out_of_scope("no_talent_or_jd_intent_detected", source="heuristic")


__all__ = [
    "OUT_OF_SCOPE_MESSAGE",
    "PROJECT_CAPABILITIES",
    "ScopeCheckResult",
    "ScopeSource",
    "check_query_scope",
]
