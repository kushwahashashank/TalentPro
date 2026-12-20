from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from talent_pro.skills import get_skill_aliases


def _escape_expr_str(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"')


def _escape_like_substring(value: str) -> str:
    return _escape_expr_str(value).replace("%", "\\%").replace("_", "\\_")


def _normalize_items(values: Sequence[str] | set[str], *, lower: bool = True) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for raw in values:
        item = str(raw).strip()
        if lower:
            item = item.lower()
        if item and item not in seen:
            seen.add(item)
            result.append(item)
    return result


def _format_str_list(values: Sequence[str]) -> str:
    return "[" + ", ".join(f'"{_escape_expr_str(v)}"' for v in values) + "]"


@dataclass(frozen=True)
class RetrievalFilters:
    required_skills: tuple[str, ...] = ()
    any_skills: tuple[str, ...] = ()
    seniority_levels: tuple[str, ...] = ()
    min_years_experience: float | None = None
    max_years_experience: float | None = None
    include_unknown_years: bool = False
    location: str | None = None
    location_exact: bool = False
    include_sections: tuple[str, ...] = ()
    exclude_sections: tuple[str, ...] = ("header",)
    candidate_ids: tuple[str, ...] = ()
    extraction_sources: tuple[str, ...] = ()


def build_milvus_filter(
    filters: RetrievalFilters | None = None,
    *,
    extra_expr: str | None = None,
    expand_skill_aliases: bool = False,
) -> str | None:
    """Compile structured filters into a Milvus/Zilliz boolean filter expression."""
    if filters is None:
        return extra_expr.strip() if extra_expr and extra_expr.strip() else None

    clauses: list[str] = []

    req_skills = _normalize_items(filters.required_skills, lower=True)
    if expand_skill_aliases and req_skills:
        for skill in req_skills:
            aliases = list(dict.fromkeys(get_skill_aliases(skill)))
            if len(aliases) == 1:
                clauses.append(f'array_contains(skills, "{_escape_expr_str(aliases[0])}")')
            else:
                clauses.append(f"array_contains_any(skills, {_format_str_list(aliases)})")
    elif len(req_skills) == 1:
        clauses.append(f'array_contains(skills, "{_escape_expr_str(req_skills[0])}")')
    elif len(req_skills) > 1:
        clauses.append(f"array_contains_all(skills, {_format_str_list(req_skills)})")

    any_skills = _normalize_items(filters.any_skills, lower=True)
    if expand_skill_aliases and any_skills:
        expanded_any: list[str] = []
        seen_any: set[str] = set()
        for skill in any_skills:
            for alias in get_skill_aliases(skill):
                if alias not in seen_any:
                    seen_any.add(alias)
                    expanded_any.append(alias)
        any_skills = expanded_any
    if len(any_skills) == 1:
        clauses.append(f'array_contains(skills, "{_escape_expr_str(any_skills[0])}")')
    elif len(any_skills) > 1:
        clauses.append(f"array_contains_any(skills, {_format_str_list(any_skills)})")

    seniorities = _normalize_items(filters.seniority_levels, lower=True)
    if len(seniorities) == 1:
        clauses.append(f'seniority_level == "{_escape_expr_str(seniorities[0])}"')
    elif len(seniorities) > 1:
        clauses.append(f"seniority_level in {_format_str_list(seniorities)}")

    min_y = filters.min_years_experience
    max_y = filters.max_years_experience
    if min_y is not None and max_y is not None and min_y > max_y:
        raise ValueError(f"min_years_experience ({min_y}) cannot exceed max_years_experience ({max_y}).")

    year_checks: list[str] = []
    if min_y is not None:
        year_checks.append(f"years_experience >= {float(min_y)}")
    if max_y is not None:
        year_checks.append(f"years_experience <= {float(max_y)}")
    if year_checks:
        known = f"(has_years_experience == true && {' && '.join(year_checks)})"
        if filters.include_unknown_years:
            clauses.append(f"({known} || has_years_experience == false)")
        else:
            clauses.append(known)

    if filters.location and filters.location.strip():
        loc = filters.location.strip().lower()
        if filters.location_exact:
            clauses.append(f'location == "{_escape_expr_str(loc)}"')
        else:
            # Note: leading-wildcard LIKE works on Zilliz Cloud; switch to location_exact=True if a cluster rejects it.
            clauses.append(f'location like "%{_escape_like_substring(loc)}%"')

    inc_secs = _normalize_items(filters.include_sections, lower=True)
    inc_set = set(inc_secs)
    if len(inc_secs) == 1:
        clauses.append(f'section_type == "{_escape_expr_str(inc_secs[0])}"')
    elif len(inc_secs) > 1:
        clauses.append(f"section_type in {_format_str_list(inc_secs)}")

    exc_secs = [s for s in _normalize_items(filters.exclude_sections, lower=True) if s not in inc_set]
    if len(exc_secs) == 1:
        clauses.append(f'section_type != "{_escape_expr_str(exc_secs[0])}"')
    elif len(exc_secs) > 1:
        clauses.append(f"section_type not in {_format_str_list(exc_secs)}")

    cand_ids = _normalize_items(filters.candidate_ids, lower=False)
    if len(cand_ids) == 1:
        clauses.append(f'candidate_id == "{_escape_expr_str(cand_ids[0])}"')
    elif len(cand_ids) > 1:
        clauses.append(f"candidate_id in {_format_str_list(cand_ids)}")

    sources = _normalize_items(filters.extraction_sources, lower=True)
    if len(sources) == 1:
        clauses.append(f'extraction_source == "{_escape_expr_str(sources[0])}"')
    elif len(sources) > 1:
        clauses.append(f"extraction_source in {_format_str_list(sources)}")

    if extra_expr and extra_expr.strip():
        extra = extra_expr.strip()
        clauses.append(f"({extra})" if clauses else extra)

    return " && ".join(clauses) if clauses else None