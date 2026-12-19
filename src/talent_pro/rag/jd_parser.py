from __future__ import annotations

import inspect
import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

logger = logging.getLogger(__name__)

ParseSource = Literal["llm", "heuristic_fallback"]

_PROMPT_PATH = Path(__file__).resolve().parents[3] / "configs" / "prompts" / "jd_parser.txt"

_DEFAULT_JD_PARSER_PROMPT = (
    "Extract job requirements from the job description and return ONLY valid JSON with keys: "
    "role_title, required_skills, nice_to_have_skills, seniority_levels, "
    "min_years_experience, max_years_experience, location, remote_allowed, search_query."
)

_ALLOWED_SENIORITIES: frozenset[str] = frozenset(
    {
        "intern",
        "junior",
        "mid",
        "senior",
        "staff",
        "principal",
        "lead",
        "manager",
        "director",
        "executive",
    }
)

_HEURISTIC_SKILL_DISPLAY: dict[str, str] = {
    "python": "Python",
    "typescript": "TypeScript",
    "javascript": "JavaScript",
    "java": "Java",
    "c++": "C++",
    "c#": "C#",
    "golang": "Go",
    "rust": "Rust",
    "sql": "SQL",
    "postgresql": "PostgreSQL",
    "postgres": "PostgreSQL",
    "mysql": "MySQL",
    "mongodb": "MongoDB",
    "redis": "Redis",
    "sqlite": "SQLite",
    "fastapi": "FastAPI",
    "django": "Django",
    "flask": "Flask",
    "sqlalchemy": "SQLAlchemy",
    "pydantic": "Pydantic",
    "pytest": "pytest",
    "node.js": "Node.js",
    "nodejs": "Node.js",
    "express": "Express",
    "react": "React",
    "next.js": "Next.js",
    "angular": "Angular",
    "redux": "Redux",
    "docker": "Docker",
    "kubernetes": "Kubernetes",
    "k8s": "Kubernetes",
    "aws": "AWS",
    "azure": "Azure",
    "gcp": "GCP",
    "ci/cd": "CI/CD",
    "git": "Git",
    "linux": "Linux",
    "kafka": "Kafka",
    "airflow": "Airflow",
    "spark": "Spark",
    "pandas": "pandas",
    "numpy": "NumPy",
    "scikit-learn": "scikit-learn",
    "pytorch": "PyTorch",
    "tensorflow": "TensorFlow",
    "langchain": "LangChain",
    "milvus": "Milvus",
    "qdrant": "Qdrant",
    "rag": "RAG",
    "rest api": "RESTful APIs",
    "rest apis": "RESTful APIs",
    "restful api": "RESTful APIs",
    "restful apis": "RESTful APIs",
    "graphql": "GraphQL",
    "etl": "ETL",
}

_PREFERRED_HEADER_RE = re.compile(
    r"^\s*(?:#{1,6}\s*|\*{1,2})?"
    r"(?:nice[\s-]*to[\s-]*have|preferred(?:\s+qualifications|\s+skills)?|"
    r"bonus(?:\s+points|\s+skills)?|good\s+to\s+have|plus)\b[:\-]?\*{0,2}\s*$",
    re.IGNORECASE,
)

_REQUIRED_HEADER_RE = re.compile(
    r"^\s*(?:#{1,6}\s*|\*{1,2})?"
    r"(?:requirements|required(?:\s+skills|\s+qualifications)?|must[\s-]*have|"
    r"qualifications|what\s+you(?:'ll)?\s+bring|responsibilities|about\s+the\s+role)\b[:\-]?\*{0,2}\s*$",
    re.IGNORECASE,
)

_YEARS_RANGE_RE = re.compile(
    r"(\d+(?:\.\d+)?)\s*(?:-|–|—|to)\s*(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)\b",
    re.IGNORECASE,
)
_YEARS_MIN_RE = re.compile(
    r"(?:(?:at\s+least|minimum(?:\s+of)?|min\.?)\s*(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)\b)"
    r"|(?:(\d+(?:\.\d+)?)\s*\+\s*(?:years?|yrs?)\b)"
    r"|(?:(\d+(?:\.\d+)?)\s*(?:years?|yrs?)\s+of\s+(?:relevant\s+|professional\s+|hands-on\s+)?experience\b)",
    re.IGNORECASE,
)

_LOCATION_LINE_RE = re.compile(
    r"^\s*(?:location|based\s+in|city)\s*[:\-]\s*(.+?)\s*$",
    re.IGNORECASE | re.MULTILINE,
)
_TITLE_LINE_RE = re.compile(
    r"^\s*(?:job\s+title|role|title|position)\s*[:\-]\s*(.+?)\s*$",
    re.IGNORECASE | re.MULTILINE,
)
_REMOTE_RE = re.compile(r"\b(?:remote|work\s+from\s+home|wfh)\b", re.IGNORECASE)

_SENIORITY_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("intern", re.compile(r"\b(?:intern|internship)\b", re.IGNORECASE)),
    ("junior", re.compile(r"\b(?:junior|jr\.?|entry[\s-]*level|fresher)\b", re.IGNORECASE)),
    ("mid", re.compile(r"\b(?:mid[\s-]*level|intermediate)\b", re.IGNORECASE)),
    ("senior", re.compile(r"\b(?:senior|sr\.?)\b", re.IGNORECASE)),
    ("staff", re.compile(r"\bstaff\b", re.IGNORECASE)),
    ("principal", re.compile(r"\bprincipal\b", re.IGNORECASE)),
    ("lead", re.compile(r"\b(?:tech(?:nical)?\s+lead|team\s+lead|lead\s+engineer|lead\s+developer)\b", re.IGNORECASE)),
    ("manager", re.compile(r"\b(?:engineering\s+manager|manager)\b", re.IGNORECASE)),
    ("director", re.compile(r"\bdirector\b", re.IGNORECASE)),
)
_TITLE_MID_RE = re.compile(r"(?<!-)\bmid\b(?!-)", re.IGNORECASE)

@dataclass(frozen=True)
class ParsedJobDescription:
    raw_text: str
    role_title: str | None
    required_skills: tuple[str, ...]
    required_skills_display: tuple[str, ...]
    nice_to_have_skills: tuple[str, ...]
    nice_to_have_skills_display: tuple[str, ...]
    seniority_levels: tuple[str, ...]
    min_years_experience: float | None
    max_years_experience: float | None
    location: str | None
    location_display: str | None
    remote_allowed: bool
    search_query: str
    parse_source: ParseSource
    warnings: tuple[str, ...] = ()


def _load_prompt(path: Path, fallback: str) -> str:
    try:
        text = path.read_text(encoding="utf-8").strip()
        if text:
            return text
    except OSError:
        pass
    return fallback


def _parse_json_payload(raw: Any) -> dict[str, Any]:
    if isinstance(raw, Mapping):
        return dict(raw)
    if isinstance(raw, str):
        cleaned = raw.strip()
        if cleaned.startswith("```"):
            cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
            cleaned = re.sub(r"\s*```$", "", cleaned)
        data = json.loads(cleaned)
        if isinstance(data, dict):
            return data
        raise ValueError("LLM JSON response must be a JSON object.")
    raise ValueError(f"Unsupported LLM response type: {type(raw).__name__}")


def _invoke_llm_json(llm_client: Any, *, system_prompt: str, user_prompt: str) -> dict[str, Any]:
    """Call llm_client.generate_json across common parameter conventions without assuming one signature."""
    fn = getattr(llm_client, "generate_json", None)
    if not callable(fn):
        raise TypeError("llm_client must expose a callable generate_json method.")

    sig = inspect.signature(fn)
    params = [p for p in sig.parameters.values() if p.kind != inspect.Parameter.VAR_KEYWORD]
    param_names = {p.name for p in params}
    accepts_kwargs = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())

    kwargs: dict[str, Any] = {}
    if "system_prompt" in param_names:
        kwargs["system_prompt"] = system_prompt
    elif "system" in param_names:
        kwargs["system"] = system_prompt

    if "user_prompt" in param_names:
        kwargs["user_prompt"] = user_prompt
    elif "prompt" in param_names:
        kwargs["prompt"] = user_prompt
    elif "messages" in param_names:
        kwargs["messages"] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

    if kwargs and all(
        p.name in kwargs or p.default is not inspect.Parameter.empty
        for p in params
        if p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    ):
        raw = fn(**kwargs)
    elif accepts_kwargs and not params:
        raw = fn(system_prompt=system_prompt, user_prompt=user_prompt)
    else:
        positional = [
            p
            for p in params
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        if len(positional) >= 2:
            raw = fn(system_prompt, user_prompt)
        elif len(positional) == 1:
            raw = fn(f"{system_prompt}\n\n{user_prompt}")
        else:
            raise TypeError(f"Could not bind arguments to generate_json{sig}.")

    return _parse_json_payload(raw)


def _dedupe_skills(raw_skills: Sequence[str]) -> tuple[tuple[str, ...], tuple[str, ...]]:
    norm_out: list[str] = []
    disp_out: list[str] = []
    seen: set[str] = set()
    for item in raw_skills:
        display = re.sub(r"\s+", " ", str(item).strip())
        norm = display.lower()
        if not norm or norm in seen:
            continue
        seen.add(norm)
        norm_out.append(norm)
        disp_out.append(display)
    return tuple(norm_out), tuple(disp_out)


def _opt_str(value: Any) -> str | None:
    if value is None:
        return None
    text = re.sub(r"\s+", " ", str(value).strip())
    return text or None


def _opt_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    return num if num >= 0 else None


def _clean_location(value: str | None) -> tuple[str | None, str | None, bool]:
    if not value:
        return None, None, False
    remote = bool(_REMOTE_RE.search(value))
    cleaned = re.sub(r"\b(?:remote|hybrid|on[\s-]*site|onsite|work\s+from\s+home|wfh)\b", "", value, flags=re.IGNORECASE)
    cleaned = re.sub(r"[/|()]+", " ", cleaned)
    cleaned = re.sub(r"\s*,\s*,+", ", ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" ,;-")
    if not cleaned:
        return None, None, remote
    return cleaned.lower(), cleaned, remote


def _build_default_query(
    role_title: str | None,
    required_display: Sequence[str],
    nice_display: Sequence[str],
    raw_text: str,
) -> str:
    parts: list[str] = []
    if role_title:
        parts.append(role_title)
    if required_display:
        parts.append("required skills: " + ", ".join(required_display[:8]))
    if nice_display:
        parts.append("preferred: " + ", ".join(nice_display[:5]))
    if parts:
        return ". ".join(parts)
    return re.sub(r"\s+", " ", raw_text).strip()[:280]


def _extract_skills_from_text(text: str) -> list[str]:
    found: list[str] = []
    seen_display: set[str] = set()
    for token, display in _HEURISTIC_SKILL_DISPLAY.items():
        pattern = rf"(?<![a-z0-9]){re.escape(token)}(?![a-z0-9])"
        if re.search(pattern, text, flags=re.IGNORECASE):
            key = display.lower()
            if key not in seen_display:
                seen_display.add(key)
                found.append(display)
    return found


def parse_job_description_heuristic(raw_text: str, *, warnings: Sequence[str] = ()) -> ParsedJobDescription:
    text = raw_text.strip()
    if not text:
        raise ValueError("Job description text must not be empty.")

    lines = [line.strip() for line in text.splitlines() if line.strip()]
    title_match = _TITLE_LINE_RE.search(text)
    role_title = _opt_str(title_match.group(1)) if title_match else None
    if not role_title and lines:
        first = re.sub(r"^#{1,6}\s+", "", lines[0]).strip()
        if 3 <= len(first) <= 80 and ":" not in first:
            role_title = first

    required_lines: list[str] = []
    preferred_lines: list[str] = []
    in_preferred = False
    for line in text.splitlines():
        if _PREFERRED_HEADER_RE.match(line):
            in_preferred = True
            continue
        if _REQUIRED_HEADER_RE.match(line):
            in_preferred = False
            continue
        if in_preferred:
            preferred_lines.append(line)
        else:
            required_lines.append(line)

    req_raw = _extract_skills_from_text("\n".join(required_lines))
    req_norm, req_disp = _dedupe_skills(req_raw)
    req_set = set(req_norm)

    nice_raw = [s for s in _extract_skills_from_text("\n".join(preferred_lines)) if s.lower() not in req_set]
    nice_norm, nice_disp = _dedupe_skills(nice_raw)

    seniorities: list[str] = []
    title_and_body = role_title or ""
    for level, pat in _SENIORITY_PATTERNS:
        if pat.search(title_and_body) or pat.search(text):
            if level not in seniorities:
                seniorities.append(level)
        elif level == "mid" and title_and_body and _TITLE_MID_RE.search(title_and_body):
            if level not in seniorities:
                seniorities.append(level)

    min_years: float | None = None
    max_years: float | None = None
    range_match = _YEARS_RANGE_RE.search(text)
    if range_match:
        min_years = float(range_match.group(1))
        max_years = float(range_match.group(2))
    else:
        min_match = _YEARS_MIN_RE.search(text)
        if min_match:
            val = next(g for g in min_match.groups() if g is not None)
            min_years = float(val)

    loc_match = _LOCATION_LINE_RE.search(text)
    loc_norm, loc_disp, loc_remote = _clean_location(loc_match.group(1) if loc_match else None)
    remote_allowed = loc_remote or bool(_REMOTE_RE.search(text))

    search_query = _build_default_query(role_title, req_disp, nice_disp, text)
    return ParsedJobDescription(
        raw_text=text,
        role_title=role_title,
        required_skills=req_norm,
        required_skills_display=req_disp,
        nice_to_have_skills=nice_norm,
        nice_to_have_skills_display=nice_disp,
        seniority_levels=tuple(seniorities),
        min_years_experience=min_years,
        max_years_experience=max_years,
        location=loc_norm,
        location_display=loc_disp,
        remote_allowed=remote_allowed,
        search_query=search_query,
        parse_source="heuristic_fallback",
        warnings=tuple(warnings),
    )


def parse_job_description(
    raw_text: str,
    *,
    llm_client: Any = None,
    allow_heuristic_fallback: bool = True,
    prompt_path: Path | None = None,
) -> ParsedJobDescription:
    """Parse a raw job description into structured search criteria via LLM with optional fallback."""
    cleaned = raw_text.strip()
    if not cleaned:
        raise ValueError("Job description text must not be empty.")

    if llm_client is None:
        if not allow_heuristic_fallback:
            raise ValueError("llm_client is required when allow_heuristic_fallback=False.")
        return parse_job_description_heuristic(cleaned)

    system_prompt = _load_prompt(prompt_path or _PROMPT_PATH, _DEFAULT_JD_PARSER_PROMPT)
    user_prompt = f"Job Description:\n{cleaned}"

    try:
        data = _invoke_llm_json(llm_client, system_prompt=system_prompt, user_prompt=user_prompt)
    except Exception as exc:
        logger.warning("JD LLM parsing failed (%s); falling back to heuristics.", exc)
        if not allow_heuristic_fallback:
            raise
        return parse_job_description_heuristic(cleaned, warnings=(f"llm_parse_failed: {exc}",))

    warnings: list[str] = []
    role_title = _opt_str(data.get("role_title"))

    raw_req = data.get("required_skills")
    raw_nice = data.get("nice_to_have_skills")
    req_norm, req_disp = _dedupe_skills(raw_req if isinstance(raw_req, list) else [])
    req_set = set(req_norm)
    nice_filtered = [s for s in (raw_nice if isinstance(raw_nice, list) else []) if str(s).strip().lower() not in req_set]
    nice_norm, nice_disp = _dedupe_skills(nice_filtered)

    raw_sen = data.get("seniority_levels")
    seniorities: list[str] = []
    if isinstance(raw_sen, list):
        for item in raw_sen:
            lvl = str(item).strip().lower()
            if lvl in _ALLOWED_SENIORITIES and lvl not in seniorities:
                seniorities.append(lvl)

    min_years = _opt_float(data.get("min_years_experience"))
    max_years = _opt_float(data.get("max_years_experience"))
    if min_years is not None and max_years is not None and min_years > max_years:
        warnings.append(f"dropped inverted max_years_experience ({max_years} < {min_years})")
        max_years = None

    loc_norm, loc_disp, loc_remote = _clean_location(_opt_str(data.get("location")))
    remote_allowed = bool(data.get("remote_allowed")) or loc_remote

    search_query = _opt_str(data.get("search_query")) or _build_default_query(
        role_title, req_disp, nice_disp, cleaned
    )

    return ParsedJobDescription(
        raw_text=cleaned,
        role_title=role_title,
        required_skills=req_norm,
        required_skills_display=req_disp,
        nice_to_have_skills=nice_norm,
        nice_to_have_skills_display=nice_disp,
        seniority_levels=tuple(seniorities),
        min_years_experience=min_years,
        max_years_experience=max_years,
        location=loc_norm,
        location_display=loc_disp,
        remote_allowed=remote_allowed,
        search_query=search_query,
        parse_source="llm",
        warnings=tuple(warnings),
    )