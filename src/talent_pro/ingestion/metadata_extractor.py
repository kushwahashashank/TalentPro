"""Structured candidate metadata extraction with LLM validation and safe fallbacks."""

from __future__ import annotations

import json
import logging
import math
import re
import time
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from talent_pro.skills import SKILL_ALIASES, canonicalize_skill_display, extract_skills_from_text

logger = logging.getLogger(__name__)

#----------------------------------------------------------------------

SeniorityLevel = Literal[
    "intern",
    "entry",
    "mid",
    "senior",
    "lead",
    "principal",
    "executive",
    "unknown",
]

ExtractionSource = Literal["llm", "llm_partial_fallback", "heuristic_fallback"]

DEFAULT_MAX_INPUT_CHARS: int = 24_000
DEFAULT_MAX_RETRIES: int = 2
DEFAULT_BASE_BACKOFF_S: float = 1.0
NON_RETRYABLE_STATUS_CODES: frozenset[int] = frozenset({400, 401, 403, 404, 422})

#----------------------------------------------------------------------

class MetadataExtractionError(Exception):
    """Raised when candidate metadata cannot be extracted."""


class _JSONParseError(ValueError):
    """Internal marker separating LLM JSON parse errors from SDK ValueErrors."""

#----------------------------------------------------------------------

@runtime_checkable
class JsonLLMClient(Protocol):
    """Minimal contract satisfied by Gemini, Groq, and Ollama client adapters."""

    def generate_json(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        temperature: float = 0.0,
    ) -> dict[str, Any] | str:
        ...


ClientEntry = JsonLLMClient | tuple[str, JsonLLMClient | None] | None

_SENIORITY_SYNONYMS: dict[str, SeniorityLevel] = {
    "intern": "intern",
    "internship": "intern",
    "trainee": "intern",
    "fresher": "entry",
    "new grad": "entry",
    "junior": "entry",
    "entry": "entry",
    "entry level": "entry",
    "entry-level": "entry",
    "associate": "entry",
    "mid": "mid",
    "mid level": "mid",
    "mid-level": "mid",
    "intermediate": "mid",
    "senior": "senior",
    "senior level": "senior",
    "senior-level": "senior",
    "sr": "senior",
    "lead": "lead",
    "lead level": "lead",
    "lead-level": "lead",
    "tech lead": "lead",
    "team lead": "lead",
    "staff": "principal",
    "principal": "principal",
    "principal level": "principal",
    "principal-level": "principal",
    "architect": "principal",
    "distinguished": "principal",
    "manager": "executive",
    "director": "executive",
    "head": "executive",
    "vp": "executive",
    "cto": "executive",
    "executive": "executive",
}

_SENIORITY_KEYWORD_PATTERNS: tuple[tuple[re.Pattern[str], SeniorityLevel], ...] = (
    (re.compile(r"\b(?:cto|vp|vice president|director|executive)\b"), "executive"),
    (re.compile(r"\b(?:principal|staff|distinguished|architect)\b"), "principal"),
    (re.compile(r"\b(?:tech lead|team lead|lead)\b"), "lead"),
    (re.compile(r"\b(?:senior|sr)\b\.?"), "senior"),
    (re.compile(r"\b(?:mid[\s\-]?level|intermediate)\b"), "mid"),
    (re.compile(r"\b(?:intern|internship|trainee)\b"), "intern"),
    (re.compile(r"\b(?:fresher|new grad|junior|entry[\s\-]?level|associate)\b"), "entry"),
)

_NULL_STRINGS: frozenset[str] = frozenset({"", "null", "none", "n/a", "na", "unknown", "-"})
_NON_PROFILE_GITHUB_SLUGS: frozenset[str] = frozenset(
    {"features", "about", "pricing", "orgs", "topics", "enterprise", "explore", "login", "join"}
)
_TRUNCATION_MARKER = "\n\n[...middle truncated for token limit...]\n\n"

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")
_PHONE_CANDIDATE_RE = re.compile(r"(?<!\w)(?:\+?\d|\(\d)[\d \t().\-]{8,19}\d(?!\w)")
_YEAR_RANGE_RE = re.compile(r"^(?:19|20)\d{2}[ \t]*[-–—/][ \t]*(?:19|20)\d{2}$")
_LINKEDIN_RE = re.compile(
    r"(?<![A-Za-z0-9.\-])(?:https?://)?(?:www\.)?linkedin\.com/in/[A-Za-z0-9_%.\-]+/?",
    re.IGNORECASE,
)
_GITHUB_RE = re.compile(
    r"(?<![A-Za-z0-9.\-])(?:https?://)?(?:www\.)?github\.com/([A-Za-z0-9_\-]+)/?",
    re.IGNORECASE,
)
_EXPERIENCE_YEARS_RE = re.compile(
    r"\b(\d{1,2}(?:\.\d{1,2})?)\s*\+?\s*(?:years?|yrs?)\s+(?:of\s+)?"
    r"(?:overall\s+|total\s+|professional\s+|relevant\s+)?experience\b",
    re.IGNORECASE,
)
_EXPERIENCE_FALSE_PREFIX_RE = re.compile(
    r"\b(?:engineers|developers|mentors|managers|architects|colleagues|peers|team\s+members|leads)"
    r"\s+(?:with|having)\s+(?:over\s+|more\s+than\s+)?$",
    re.IGNORECASE,
)
_YEAR_RANGE_VALUE_RE = re.compile(
    r"(\d+(?:\.\d+)?)\s*(?:years?|yrs?)?\s*(?:[-–—]|to)\s*(\d+(?:\.\d+)?)\s*(?:years?|yrs?)\b"
)
_MONTH_RANGE_VALUE_RE = re.compile(
    r"(\d+(?:\.\d+)?)\s*(?:months?|mos?)?\s*(?:[-–—]|to)\s*(\d+(?:\.\d+)?)\s*(?:months?|mos?)\b"
)
_YEARS_VALUE_RE = re.compile(r"(-?\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)\b")
_MONTHS_VALUE_RE = re.compile(r"(-?\d+(?:\.\d+)?)\s*(?:months?|mos?)\b")
_PLACEHOLDER_VALUE_RE = re.compile(r"^\[[^\]]+\]$")
_REMOTE_ONLY_RE = re.compile(
    r"^(?:open\s+to\s+|100%\s+|fully\s+)?(?:remote(?:\s+only)?|work[\s\-]+from[\s\-]+home|wfh)$",
    re.IGNORECASE,
)
_LOCATION_LABEL_RE = re.compile(
    r"^\s*(current\s+location|location|work\s+location|preferred\s+location|based\s+in|city|work\s+mode)\s*[:\-]\s*(.+?)\s*$",
    re.IGNORECASE | re.MULTILINE,
)
_SECTION_HEADING_RE = re.compile(
    r"^\s*(?:summary|objective|profile|experience|work\s+experience|employment|skills|technical\s+skills|projects|education|certifications)\b",
    re.IGNORECASE,
)
_HEADER_REMOTE_RE = re.compile(
    r"(?:^|[|,•·/(\[\-–—:\s])(?:(?:100%\s+|fully\s+)?(?:remote|work[\s\-]+from[\s\-]+home|wfh))(?=$|[|,•·/)\]\-–—;])",
    re.IGNORECASE | re.MULTILINE,
)
_BODY_REMOTE_RE = re.compile(
    r"(?:^|[|,(\[\-–—•·/:]\s*)(?:(?:100%\s+|fully\s+)?(?:remote|work[\s\-]+from[\s\-]+home|wfh))(?=\s*(?:$|[|,)\]\-–—•·/;]))",
    re.IGNORECASE | re.MULTILINE,
)
_PLAIN_NUMBER_RE = re.compile(r"-?\d+(?:\.\d+)?")
_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)

_DEFAULT_SYSTEM_PROMPT = (
    "You are a precise resume information extractor. "
    "Return strictly one valid JSON object matching the requested schema. "
    "Never invent credentials, dates, or contact details not present in the resume."
)

_DEFAULT_USER_PROMPT = """Extract structured candidate metadata from the resume text below and return a single JSON object with these exact keys:
- "full_name": string or null
- "email": string or null
- "phone": string or null
- "location": string (city, state/country; or "Remote" if remote/work-from-home is stated without a city/region) or null
- "linkedin_url": string or null
- "github_url": string or null
- "total_years_exp": number (float >= 0.0, <= 60.0) or null (return null if dates are missing or placeholders)
- "seniority_level": one of ["intern", "entry", "mid", "senior", "lead", "principal", "executive", "unknown"]
- "role_titles": array of distinct job titles held
- "skills": array of concrete technical tools, programming languages, frameworks, APIs, and domain skills explicitly mentioned anywhere in the resume (Summary, Skills, Experience, and Projects), using concise canonical names (e.g., "Express", "REST API", "Pydantic", "CI/CD")
- "education_degrees": array of degrees (e.g., "B.Tech Computer Science")
- "certifications": array of certifications/licenses
- "languages": array of spoken human languages
- "summary": concise 1-2 sentence objective summary grounded only in the resume

Use null for missing scalar values and [] for missing arrays. Output JSON only.

RESUME TEXT:
{resume_text}
"""


def _format_years_for_log(value: float | None) -> str:
    return f"{value:.2f}" if value is not None else "unknown"


def _dedupe_strings(values: list[str], *, normalize_skills: bool = False) -> list[str]:
    seen: set[str] = set()
    output: list[str] = []
    for raw in values:
        item = raw.strip()
        if not item or item.lower() in _NULL_STRINGS:
            continue
        if normalize_skills:
            item = canonicalize_skill_display(item)
        key = item.lower()
        if key not in seen:
            seen.add(key)
            output.append(item)
    return output


def _coerce_str_list(value: Any, *, split_commas: bool) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        pattern = r"[,;\n]+" if split_commas else r"[;\n]+"
        return [part.strip() for part in re.split(pattern, value) if part.strip()]
    if isinstance(value, (list, tuple, set)):
        items: list[str] = []
        for elem in value:
            if elem is None:
                continue
            if isinstance(elem, str):
                if elem.strip():
                    items.append(elem.strip())
            elif isinstance(elem, (int, float)) and not isinstance(elem, bool):
                items.append(str(elem))
            else:
                raise ValueError(f"Expected string elements in list, got {type(elem).__name__}.")
        return items
    raise ValueError(f"Expected list of strings, got {type(value).__name__}.")


class CandidateMetadata(BaseModel):
    """Typed candidate profile used for Zilliz/Milvus payload filtering and UI display."""

    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)

    full_name: str | None = None
    email: str | None = None
    phone: str | None = None
    location: str | None = None
    linkedin_url: str | None = None
    github_url: str | None = None
    total_years_exp: float | None = Field(default=None, ge=0.0, le=60.0)
    seniority_level: SeniorityLevel = "unknown"
    role_titles: list[str] = Field(default_factory=list)
    skills: list[str] = Field(default_factory=list)
    education_degrees: list[str] = Field(default_factory=list)
    certifications: list[str] = Field(default_factory=list)
    languages: list[str] = Field(default_factory=list)
    summary: str | None = None
    extraction_source: ExtractionSource = "llm"
    extraction_warnings: list[str] = Field(default_factory=list)

    @field_validator(
        "full_name",
        "email",
        "phone",
        "location",
        "linkedin_url",
        "github_url",
        "summary",
        mode="before",
    )
    @classmethod
    def _clean_optional_str(cls, value: Any) -> str | None:
        if value is None or isinstance(value, bool):
            return None
        if isinstance(value, (dict, list, tuple, set)):
            raise ValueError(f"Expected string or null, got {type(value).__name__}.")
        if not isinstance(value, (str, int, float)):
            raise ValueError(f"Unsupported type: {type(value).__name__}.")
        text = str(value).strip()
        return None if text.lower() in _NULL_STRINGS else text

    @field_validator("location", mode="after")
    @classmethod
    def _normalize_location(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if _REMOTE_ONLY_RE.match(value):
            return "Remote"
        return value

    @field_validator("total_years_exp", mode="before")
    @classmethod
    def _coerce_years_exp(cls, value: Any) -> float | None:
        if value is None or value == "" or isinstance(value, bool):
            return None
        if isinstance(value, (int, float)):
            num = float(value)
        elif isinstance(value, str):
            text = value.strip().lower()
            if text in _NULL_STRINGS:
                return None

            year_range = _YEAR_RANGE_VALUE_RE.search(text)
            month_range = _MONTH_RANGE_VALUE_RE.search(text)
            years_match = _YEARS_VALUE_RE.search(text)
            months_match = _MONTHS_VALUE_RE.search(text)

            if year_range:
                num = float(year_range.group(1))
            elif month_range:
                num = float(month_range.group(1)) / 12.0
            elif years_match or months_match:
                years = float(years_match.group(1)) if years_match else 0.0
                months = float(months_match.group(1)) if months_match else 0.0
                num = years + (months / 12.0)
            else:
                plain_match = _PLAIN_NUMBER_RE.search(text)
                if not plain_match:
                    raise ValueError(f"Cannot parse total_years_exp from '{value}'.")
                num = float(plain_match.group(0))
        else:
            raise ValueError(f"Invalid type for total_years_exp: {type(value).__name__}.")

        if not math.isfinite(num):
            raise ValueError("total_years_exp must be finite.")
        if num < 0.0:
            return 0.0
        # Leave values > 60.0 unclamped so Field(le=60.0) triggers ValidationError.
        return round(num, 2)

    @field_validator("seniority_level", mode="before")
    @classmethod
    def _normalize_seniority(cls, value: Any) -> SeniorityLevel:
        if not isinstance(value, str):
            return "unknown"
        key = re.sub(r"\s+", " ", value.strip().lower())
        if key in _SENIORITY_SYNONYMS:
            return _SENIORITY_SYNONYMS[key]
        for pattern, level in _SENIORITY_KEYWORD_PATTERNS:
            if pattern.search(key):
                return level
        return "unknown"

    @field_validator("skills", "languages", mode="before")
    @classmethod
    def _coerce_comma_lists(cls, value: Any) -> list[str]:
        return _coerce_str_list(value, split_commas=True)

    @field_validator("role_titles", "education_degrees", "certifications", mode="before")
    @classmethod
    def _coerce_semicolon_lists(cls, value: Any) -> list[str]:
        return _coerce_str_list(value, split_commas=False)

    @field_validator("skills", mode="after")
    @classmethod
    def _normalize_skills(cls, value: list[str]) -> list[str]:
        return _dedupe_strings(value, normalize_skills=True)

    @field_validator("role_titles", "education_degrees", "certifications", "languages", mode="after")
    @classmethod
    def _dedupe_fields(cls, value: list[str]) -> list[str]:
        return _dedupe_strings(value)


_SCHEMA_KEYS: frozenset[str] = frozenset(CandidateMetadata.model_fields) - {
    "extraction_source",
    "extraction_warnings",
}


def _normalize_url(url: str) -> str:
    stripped = url.strip().rstrip(".,;)")
    if stripped.lower().startswith(("http://", "https://")):
        return stripped
    return f"https://{stripped}"


def _extract_location_heuristic(text: str) -> str | None:
    """Extract explicit location labels or delimited 'Remote' indicators from resume text."""
    work_mode_remote = False
    for match in _LOCATION_LABEL_RE.finditer(text):
        label = match.group(1).strip().lower()
        raw_val = re.split(r"[|•·;\n]", match.group(2), maxsplit=1)[0].strip(" ,;-")
        if (
            not raw_val
            or raw_val.lower() in _NULL_STRINGS
            or _PLACEHOLDER_VALUE_RE.match(raw_val)
            or len(raw_val) > 80
            or "@" in raw_val
            or "http://" in raw_val.lower()
            or "https://" in raw_val.lower()
        ):
            continue
        if _REMOTE_ONLY_RE.match(raw_val):
            if label == "work mode":
                work_mode_remote = True
                continue
            return "Remote"
        if label != "work mode":
            return raw_val

    if work_mode_remote:
        return "Remote"

    header_lines: list[str] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if header_lines and _SECTION_HEADING_RE.match(line):
            break
        header_lines.append(line)
        if len(header_lines) >= 12:
            break

    header_block = "\n".join(header_lines)
    if header_block and _HEADER_REMOTE_RE.search(header_block):
        return "Remote"

    if _BODY_REMOTE_RE.search(text):
        return "Remote"

    return None


def _extract_contact_heuristics(text: str) -> dict[str, Any]:
    """Deterministically extract high-precision fields from raw resume text."""
    email_match = _EMAIL_RE.search(text)
    linkedin_match = _LINKEDIN_RE.search(text)

    github_url: str | None = None
    for match in _GITHUB_RE.finditer(text):
        slug = match.group(1).lower()
        if slug not in _NON_PROFILE_GITHUB_SLUGS:
            github_url = _normalize_url(match.group(0))
            break

    phone: str | None = None
    for match in _PHONE_CANDIDATE_RE.finditer(text):
        candidate = match.group(0).strip()
        if _YEAR_RANGE_RE.match(candidate):
            continue
        digits = re.sub(r"\D", "", candidate)
        if 10 <= len(digits) <= 15:
            phone = candidate
            break

    valid_years: list[float] = []
    for match in _EXPERIENCE_YEARS_RE.finditer(text):
        prefix = text[max(0, match.start() - 40) : match.start()]
        if _EXPERIENCE_FALSE_PREFIX_RE.search(prefix):
            continue
        years = float(match.group(1))
        if 0.0 <= years <= 50.0:
            valid_years.append(years)

    return {
        "email": email_match.group(0) if email_match else None,
        "phone": phone,
        "location": _extract_location_heuristic(text),
        "linkedin_url": _normalize_url(linkedin_match.group(0)) if linkedin_match else None,
        "github_url": github_url,
        "total_years_exp": max(valid_years) if valid_years else None,
    }


def _truncate_resume_text(text: str, max_chars: int) -> tuple[str, bool]:
    if len(text) <= max_chars:
        return text, False
    available = max_chars - len(_TRUNCATION_MARKER)
    if available <= 0:
        return text[:max_chars], True
    # Preserve top (contact/summary/latest roles) and bottom (education/certs).
    head_len = int(available * 0.75)
    tail_len = available - head_len
    tail = text[-tail_len:] if tail_len else ""
    return f"{text[:head_len]}{_TRUNCATION_MARKER}{tail}", True


def _load_prompt_template(prompt_path: str | Path | None) -> str:
    if prompt_path is None:
        return _DEFAULT_USER_PROMPT
    path = Path(prompt_path)
    try:
        if not path.is_file():
            logger.warning("Prompt template not found at %s; using built-in default.", path)
            return _DEFAULT_USER_PROMPT
        content = path.read_text(encoding="utf-8").strip()
    except (OSError, UnicodeDecodeError) as exc:
        logger.warning(
            "Could not read prompt template at %s (%s); using built-in default.",
            path,
            type(exc).__name__,
        )
        return _DEFAULT_USER_PROMPT
    if not content:
        logger.warning("Prompt template at %s is empty; using built-in default.", path)
        return _DEFAULT_USER_PROMPT
    return content


def _parse_json_object(payload: dict[str, Any] | str) -> dict[str, Any]:
    """Parse a JSON object from a dict, raw string, fenced code block, or noisy text."""
    if isinstance(payload, dict):
        return payload

    if not isinstance(payload, str):
        raise ValueError(f"Expected dict or JSON str from LLM, got {type(payload).__name__}.")

    stripped = payload.strip()
    if not stripped:
        raise ValueError("LLM returned empty response.")

    candidates: list[str] = [stripped]
    for fenced in _CODE_FENCE_RE.findall(stripped):
        candidates.insert(0, fenced.strip())

    for text in candidates:
        try:
            parsed = json.loads(text)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass

    # Fallback: pick the decodable JSON object best matching CandidateMetadata keys.
    decoder = json.JSONDecoder()
    best_obj: dict[str, Any] | None = None
    best_score: tuple[int, int] = (-1, -1)

    for idx, char in enumerate(stripped):
        if char != "{":
            continue
        try:
            parsed, _ = decoder.raw_decode(stripped, idx)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            known_hits = sum(1 for key in parsed if key in _SCHEMA_KEYS)
            score = (known_hits, len(parsed))
            if score > best_score:
                best_score = score
                best_obj = parsed

    if best_obj is not None:
        return best_obj

    raise ValueError("No valid JSON object found in LLM response.")


def _format_user_prompt(template: str, resume_text: str) -> str:
    """Safely substitute resume text without interpreting JSON braces in the template."""
    if "{resume_text}" in template:
        return template.replace("{resume_text}", resume_text)
    return f"{template.rstrip()}\n\nRESUME TEXT:\n{resume_text}"


def _extract_skills_heuristic(text: str) -> list[str]:
    """Match unambiguous technical skill terms using shared canonical skill patterns."""
    return extract_skills_from_text(text)


def _merge_with_heuristics(
    metadata: CandidateMetadata,
    heuristics: dict[str, Any],
    resume_text: str,
) -> CandidateMetadata:
    """Fill missing deterministic fields and merge missed canonical skills without overwriting LLM output."""
    updates: dict[str, Any] = {}
    warnings = list(metadata.extraction_warnings)

    for key in ("email", "phone", "location", "linkedin_url", "github_url"):
        if not getattr(metadata, key) and heuristics.get(key):
            updates[key] = heuristics[key]

    heuristic_years = heuristics.get("total_years_exp")
    if (
        (metadata.total_years_exp is None or metadata.total_years_exp == 0.0)
        and heuristic_years is not None
        and float(heuristic_years) > 0.0
    ):
        updates["total_years_exp"] = float(heuristic_years)
        warnings.append(
            f"Filled total_years_exp={heuristic_years} using regex heuristic fallback."
        )

    heuristic_skills = _extract_skills_heuristic(resume_text)
    if heuristic_skills:
        if not metadata.skills:
            updates["skills"] = heuristic_skills
            warnings.append(
                f"Filled {len(heuristic_skills)} skill(s) using heuristic alias matching."
            )
        else:
            existing_keys = {s.lower() for s in metadata.skills}
            added = [s for s in heuristic_skills if s.lower() not in existing_keys]
            if added:
                updates["skills"] = _dedupe_strings(
                    [*metadata.skills, *added],
                    normalize_skills=True,
                )
                warnings.append(
                    f"Added {len(added)} skill(s) missed by LLM via heuristic alias matching: "
                    f"{', '.join(added)}."
                )

    if warnings != metadata.extraction_warnings:
        updates["extraction_warnings"] = warnings

    return metadata.model_copy(update=updates) if updates else metadata


def _score_partial_payload(raw_payload: dict[str, Any]) -> tuple[int, int]:
    """Score a parsed dict as (non-empty valid fields, total valid fields)."""
    non_empty = 0
    total_valid = 0

    for field_name in _SCHEMA_KEYS:
        if field_name not in raw_payload:
            continue
        try:
            probe = CandidateMetadata.model_validate({field_name: raw_payload[field_name]})
        except ValidationError:
            continue
        total_valid += 1
        if getattr(probe, field_name) not in (None, [], 0.0, "unknown"):
            non_empty += 1

    return (non_empty, total_valid)


def _salvage_partial_payload(
    raw_payload: dict[str, Any],
    heuristics: dict[str, Any],
    resume_text: str,
    warnings: list[str],
) -> CandidateMetadata | None:
    """Validate field-by-field so one malformed LLM field doesn't discard the rest."""
    valid_data: dict[str, Any] = {}
    skipped_fields: list[str] = []

    for field_name in _SCHEMA_KEYS:
        if field_name not in raw_payload:
            continue
        try:
            probe = CandidateMetadata.model_validate({field_name: raw_payload[field_name]})
            valid_data[field_name] = getattr(probe, field_name)
        except ValidationError:
            skipped_fields.append(field_name)

    if not valid_data:
        return None

    salvage_warnings = list(warnings)
    if skipped_fields:
        salvage_warnings.append(
            f"Dropped invalid LLM fields during partial salvage: {', '.join(sorted(skipped_fields))}."
        )

    metadata = CandidateMetadata(
        **valid_data,
        extraction_source="llm_partial_fallback",
        extraction_warnings=salvage_warnings,
    )
    return _merge_with_heuristics(metadata, heuristics, resume_text)


def _build_heuristic_metadata(
    resume_text: str,
    heuristics: dict[str, Any],
    warnings: list[str],
) -> CandidateMetadata:
    """Build a best-effort metadata object using deterministic regex rules only."""
    return CandidateMetadata(
        email=heuristics.get("email"),
        phone=heuristics.get("phone"),
        location=heuristics.get("location"),
        linkedin_url=heuristics.get("linkedin_url"),
        github_url=heuristics.get("github_url"),
        total_years_exp=heuristics.get("total_years_exp"),
        skills=_extract_skills_heuristic(resume_text),
        extraction_source="heuristic_fallback",
        extraction_warnings=list(warnings),
    )


def _summarize_validation_error(exc: ValidationError) -> str:
    details: list[str] = []
    for err in exc.errors()[:5]:
        loc = ".".join(str(part) for part in err.get("loc", ()))
        msg = err.get("msg", "invalid value")
        details.append(f"{loc}: {msg}" if loc else msg)
    return "; ".join(details)


def _iter_exception_chain(exc: BaseException) -> Iterator[BaseException]:
    """Yield exc and its chained cause/context exceptions, prioritizing __cause__."""
    seen: set[int] = set()
    stack: list[BaseException] = [exc]
    while stack:
        current = stack.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        yield current
        if not current.__suppress_context__ and current.__context__ is not None:
            stack.append(current.__context__)
        if current.__cause__ is not None:
            stack.append(current.__cause__)


def _extract_status_code(exc: BaseException) -> int | None:
    """Extract an HTTP status code from Groq, Ollama, Gemini, or httpx errors."""
    for current in _iter_exception_chain(exc):
        for attr in ("status_code", "code"):
            val = getattr(current, attr, None)
            if isinstance(val, int) and not isinstance(val, bool) and 100 <= val <= 599:
                return val
        response = getattr(current, "response", None)
        if response is not None:
            val = getattr(response, "status_code", None)
            if isinstance(val, int) and not isinstance(val, bool) and 100 <= val <= 599:
                return val
    return None


def _has_connection_refused(exc: BaseException) -> bool:
    """Return True if exc or its cause/context chain signals a refused connection."""
    for current in _iter_exception_chain(exc):
        if isinstance(current, ConnectionRefusedError) or "connection refused" in str(current).lower():
            return True
    return False


def _is_non_retryable_error(exc: BaseException) -> bool:
    """Return True for config/auth/model errors or refused connections that won't self-heal on retry."""
    status_code = _extract_status_code(exc)
    if status_code in NON_RETRYABLE_STATUS_CODES:
        return True
    return _has_connection_refused(exc)


def _format_failure_reason(exc: BaseException | None) -> str:
    """Format a concise failure label including HTTP status or connection-refused context."""
    if exc is None:
        return "unknown error"
    if isinstance(exc, _JSONParseError):
        return "JSONParseError"
    name = type(exc).__name__
    status_code = _extract_status_code(exc)
    if status_code is not None:
        return f"{name} (HTTP {status_code})"
    if _has_connection_refused(exc) and not isinstance(exc, ConnectionRefusedError):
        return f"{name} (connection refused)"
    return name


def _describe_client(client: JsonLLMClient, index: int) -> str:
    """Build a readable label from common client adapter attributes."""
    provider = getattr(client, "provider", None)
    model = getattr(client, "model", None) or getattr(client, "model_name", None)
    if provider and model:
        return f"{provider}:{model}"
    if model:
        return f"{type(client).__name__}:{model}"
    if provider:
        return f"{provider}:{type(client).__name__}"
    return f"{type(client).__name__}[{index}]"


def _normalize_client_chain(
    llm_client: JsonLLMClient | FallbackJsonLLMClient | Sequence[ClientEntry] | None,
) -> list[tuple[str, JsonLLMClient]]:
    """Normalize a single client, FallbackJsonLLMClient, or sequence into (label, client) pairs."""
    if llm_client is None:
        return []
    if isinstance(llm_client, FallbackJsonLLMClient):
        return list(llm_client.clients)
    if isinstance(llm_client, (str, bytes)):
        raise TypeError(
            f"Expected JsonLLMClient or sequence of clients, got {type(llm_client).__name__}."
        )
    if isinstance(llm_client, JsonLLMClient):
        return [(_describe_client(llm_client, 0), llm_client)]
    if not isinstance(llm_client, Sequence):
        raise TypeError(
            "Expected JsonLLMClient, FallbackJsonLLMClient, sequence of clients, or None; "
            f"got {type(llm_client).__name__}."
        )

    chain: list[tuple[str, JsonLLMClient]] = []
    for idx, entry in enumerate(llm_client):
        if entry is None:
            logger.info("Skipping unconfigured LLM client entry at index %d (None).", idx)
            continue

        label: str | None = None
        candidate: Any = entry
        if isinstance(entry, tuple) and len(entry) == 2 and isinstance(entry[0], str):
            label, candidate = entry
            if candidate is None:
                logger.info("Skipping unconfigured LLM client '%s' (None).", label)
                continue

        if isinstance(candidate, FallbackJsonLLMClient):
            chain.extend(candidate.clients)
            continue

        if not isinstance(candidate, JsonLLMClient):
            raise TypeError(
                f"LLM client entry at index {idx} does not satisfy JsonLLMClient protocol "
                f"(got {type(candidate).__name__})."
            )

        resolved_label = label.strip() if label and label.strip() else _describe_client(candidate, idx)
        chain.append((resolved_label, candidate))

    return chain


class FallbackJsonLLMClient:
    """Tries each JsonLLMClient in priority order until one returns a response."""

    def __init__(self, clients: Sequence[ClientEntry]) -> None:
        normalized = _normalize_client_chain(clients)
        if not normalized:
            raise ValueError("FallbackJsonLLMClient requires at least one valid client.")
        self.clients: tuple[tuple[str, JsonLLMClient], ...] = tuple(normalized)
        self.last_used_label: str | None = None

    def generate_json(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        temperature: float = 0.0,
    ) -> dict[str, Any] | str:
        errors: list[tuple[str, Exception]] = []

        for label, client in self.clients:
            try:
                result = client.generate_json(
                    prompt,
                    system_prompt=system_prompt,
                    temperature=temperature,
                )
                self.last_used_label = label
                if errors:
                    logger.info(
                        "Succeeded with fallback LLM %s after %d failure(s).",
                        label,
                        len(errors),
                    )
                return result
            except Exception as exc:
                errors.append((label, exc))
                logger.warning(
                    "LLM %s failed (%s); trying next fallback.",
                    label,
                    _format_failure_reason(exc),
                )

        summary = "; ".join(f"{label}: {_format_failure_reason(exc)}" for label, exc in errors)
        last_exc = errors[-1][1]
        raise RuntimeError(f"All LLM clients failed ({summary})") from last_exc


def extract_metadata(
    resume_text: str,
    llm_client: JsonLLMClient | FallbackJsonLLMClient | Sequence[ClientEntry] | None = None,
    *,
    prompt_path: str | Path | None = None,
    system_prompt: str = _DEFAULT_SYSTEM_PROMPT,
    max_input_chars: int = DEFAULT_MAX_INPUT_CHARS,
    max_retries: int = DEFAULT_MAX_RETRIES,
    base_backoff_s: float = DEFAULT_BASE_BACKOFF_S,
    allow_heuristic_fallback: bool = True,
    temperature: float = 0.0,
) -> CandidateMetadata:
    """Extract validated CandidateMetadata from cleaned resume text.

    Supports a single JsonLLMClient, a FallbackJsonLLMClient, or a prioritized
    sequence of clients (or (label, client) pairs). Advances to the next model
    on API/network errors, JSON parse failures, or schema validation failures
    after per-client retries. If all models fail, salvages the strongest partial
    JSON payload (when available) or falls back to deterministic heuristics,
    even if allow_heuristic_fallback=False is passed. When no LLM client is
    provided, allow_heuristic_fallback controls whether to fall back or raise.
    """
    if not isinstance(resume_text, str):
        raise TypeError(f"Expected str for resume_text, got {type(resume_text).__name__}.")

    cleaned_input = resume_text.strip()
    if not cleaned_input:
        raise MetadataExtractionError("Cannot extract metadata from empty resume text.")
    if max_retries < 0:
        raise ValueError("max_retries must be >= 0.")
    if max_input_chars < 200:
        raise ValueError("max_input_chars must be >= 200.")
    if not math.isfinite(base_backoff_s) or base_backoff_s < 0.0:
        raise ValueError("base_backoff_s must be a finite number >= 0.")

    heuristics = _extract_contact_heuristics(cleaned_input)
    warnings: list[str] = []

    client_chain = _normalize_client_chain(llm_client)
    if not client_chain:
        if allow_heuristic_fallback:
            warnings.append("No LLM client provided; used heuristic extraction only.")
            logger.info("Extracting resume metadata via heuristic fallback (no LLM client).")
            return _build_heuristic_metadata(cleaned_input, heuristics, warnings)
        raise MetadataExtractionError("No LLM client provided and heuristic fallback is disabled.")

    bounded_text, was_truncated = _truncate_resume_text(cleaned_input, max_input_chars)
    if was_truncated:
        warnings.append(
            f"Resume text truncated from {len(cleaned_input)} to {max_input_chars} chars before LLM extraction."
        )

    template = _load_prompt_template(prompt_path)
    base_prompt = _format_user_prompt(template, bounded_text)

    total_attempts_used = 0
    failure_summaries: list[str] = []
    best_parsed_dict: dict[str, Any] | None = None
    best_parsed_label: str | None = None
    best_parsed_score: tuple[int, int] = (-1, -1)

    for client_idx, (label, client) in enumerate(client_chain):
        current_prompt = base_prompt
        client_last_error: Exception | None = None
        client_attempts = 0
        has_next_client = client_idx < len(client_chain) - 1

        for attempt in range(max_retries + 1):
            client_attempts = attempt + 1
            total_attempts_used += 1
            parsed_dict: dict[str, Any] | None = None
            try:
                raw_response = client.generate_json(
                    current_prompt,
                    system_prompt=system_prompt,
                    temperature=temperature,
                )
                try:
                    parsed_dict = _parse_json_object(raw_response)
                except ValueError as parse_exc:
                    raise _JSONParseError(str(parse_exc)) from parse_exc

                validated = CandidateMetadata.model_validate(
                    {
                        **parsed_dict,
                        "extraction_source": "llm",
                        "extraction_warnings": list(warnings),
                    }
                )
                try:
                    enriched = _merge_with_heuristics(validated, heuristics, cleaned_input)
                except Exception as merge_exc:
                    logger.warning(
                        "Heuristic enrichment failed after valid LLM extraction (%s); returning LLM result.",
                        type(merge_exc).__name__,
                    )
                    enriched = validated

                if isinstance(llm_client, FallbackJsonLLMClient):
                    llm_client.last_used_label = label

                if failure_summaries:
                    failover_warnings = list(enriched.extraction_warnings)
                    failover_warnings.append(
                        f"Succeeded with fallback LLM '{label}' after earlier failure(s): "
                        f"{'; '.join(failure_summaries)}."
                    )
                    enriched = enriched.model_copy(update={"extraction_warnings": failover_warnings})

                logger.info(
                    "Extracted candidate metadata via LLM %s (attempt=%d/%d, skills=%d, years=%s, warnings=%d)",
                    label,
                    client_attempts,
                    max_retries + 1,
                    len(enriched.skills),
                    _format_years_for_log(enriched.total_years_exp),
                    len(enriched.extraction_warnings),
                )
                return enriched

            except ValidationError as exc:
                client_last_error = exc
                if parsed_dict is not None:
                    score = _score_partial_payload(parsed_dict)
                    if score > best_parsed_score:
                        best_parsed_score = score
                        best_parsed_dict = parsed_dict
                        best_parsed_label = label

                err_summary = _summarize_validation_error(exc)
                logger.warning(
                    "Metadata schema validation failed for %s (attempt=%d/%d): %s",
                    label,
                    client_attempts,
                    max_retries + 1,
                    err_summary,
                )
                current_prompt = (
                    f"{base_prompt}\n\n"
                    f"Your previous JSON failed schema validation ({err_summary}). "
                    "Fix those fields and return strictly one valid JSON object."
                )

            except _JSONParseError as exc:
                client_last_error = exc
                logger.warning(
                    "Metadata JSON parse failed for %s (attempt=%d/%d): %s",
                    label,
                    client_attempts,
                    max_retries + 1,
                    exc,
                )
                current_prompt = (
                    f"{base_prompt}\n\n"
                    f"Your previous response was not valid JSON ({exc}). "
                    "Return strictly one valid JSON object with no markdown fences or commentary."
                )

            except Exception as exc:
                client_last_error = exc
                status_code = _extract_status_code(exc)
                non_retryable = _is_non_retryable_error(exc)
                logger.warning(
                    "LLM call failed for %s (attempt=%d/%d, status=%s, non_retryable=%s): %s",
                    label,
                    client_attempts,
                    max_retries + 1,
                    status_code,
                    non_retryable,
                    type(exc).__name__,
                )
                if non_retryable:
                    break
                if attempt < max_retries and base_backoff_s > 0.0:
                    time.sleep(base_backoff_s * (2 ** attempt))

        reason = _format_failure_reason(client_last_error)
        failure_summaries.append(f"{label}: {reason}")
        if has_next_client:
            next_label = client_chain[client_idx + 1][0]
            logger.warning(
                "Exhausted %s after %d attempt(s) (%s); switching to next model '%s'.",
                label,
                client_attempts,
                reason,
                next_label,
            )

    if best_parsed_dict is not None:
        try:
            salvaged = _salvage_partial_payload(
                best_parsed_dict,
                heuristics,
                cleaned_input,
                warnings
                + [
                    f"LLM validation failed across {len(client_chain)} model(s) "
                    f"({'; '.join(failure_summaries)}); salvaged partial fields from '{best_parsed_label}'."
                ],
            )
        except Exception as salvage_exc:
            logger.warning(
                "Partial LLM metadata salvage failed (%s); falling back to heuristics.",
                type(salvage_exc).__name__,
            )
            salvaged = None

        if salvaged is not None:
            logger.warning(
                "Using partial LLM metadata salvage from %s (skills=%d, years=%s).",
                best_parsed_label,
                len(salvaged.skills),
                _format_years_for_log(salvaged.total_years_exp),
            )
            return salvaged

    summary = "; ".join(failure_summaries) if failure_summaries else "unknown error"
    if not allow_heuristic_fallback:
        logger.warning(
            "allow_heuristic_fallback=False was passed, but overriding to fall back to heuristics after LLM error (%s).",
            summary,
        )
    warnings.append(
        f"LLM extraction failed across {len(client_chain)} model(s) after {total_attempts_used} attempt(s) "
        f"({summary}); used heuristic fallback."
    )
    logger.warning("Falling back to heuristic metadata extraction (%s).", summary)
    return _build_heuristic_metadata(cleaned_input, heuristics, warnings)


__all__ = [
    "CandidateMetadata",
    "ClientEntry",
    "DEFAULT_BASE_BACKOFF_S",
    "DEFAULT_MAX_INPUT_CHARS",
    "DEFAULT_MAX_RETRIES",
    "ExtractionSource",
    "FallbackJsonLLMClient",
    "JsonLLMClient",
    "MetadataExtractionError",
    "NON_RETRYABLE_STATUS_CODES",
    "SKILL_ALIASES",
    "SeniorityLevel",
    "extract_metadata",
]