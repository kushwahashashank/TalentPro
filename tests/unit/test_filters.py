from __future__ import annotations

import pytest

from talent_pro.retrieval.filters import RetrievalFilters, build_milvus_filter


def test_default_excludes_header() -> None:
    assert build_milvus_filter(RetrievalFilters()) == 'section_type != "header"'


def test_include_header_overrides_default_exclusion() -> None:
    expr = build_milvus_filter(RetrievalFilters(include_sections=("header",)))
    assert expr == 'section_type == "header"'


def test_skills_and_seniority() -> None:
    expr = build_milvus_filter(
        RetrievalFilters(
            required_skills=("Python", "sql", "python"),
            any_skills=("FastAPI", "Django"),
            seniority_levels=("Senior", "staff"),
        )
    )
    assert expr == (
        'array_contains_all(skills, ["python", "sql"]) '
        '&& array_contains_any(skills, ["fastapi", "django"]) '
        '&& seniority_level in ["senior", "staff"] '
        '&& section_type != "header"'
    )


def test_years_experience_guards_sentinel() -> None:
    strict = build_milvus_filter(RetrievalFilters(min_years_experience=3, max_years_experience=8))
    assert strict == (
        '(has_years_experience == true && years_experience >= 3.0 && years_experience <= 8.0) '
        '&& section_type != "header"'
    )

    with_unknown = build_milvus_filter(
        RetrievalFilters(min_years_experience=3, include_unknown_years=True)
    )
    assert with_unknown == (
        '((has_years_experience == true && years_experience >= 3.0) || has_years_experience == false) '
        '&& section_type != "header"'
    )


def test_invalid_years_range_raises() -> None:
    with pytest.raises(ValueError, match="cannot exceed"):
        build_milvus_filter(RetrievalFilters(min_years_experience=6, max_years_experience=2))


def test_location_escaping_and_exact_mode() -> None:
    sub = build_milvus_filter(RetrievalFilters(location='New "100%"_York', exclude_sections=()))
    assert sub == 'location like "%new \\"100\\%\\"\\_york%"'

    exact = build_milvus_filter(RetrievalFilters(location="Bengaluru", location_exact=True, exclude_sections=()))
    assert exact == 'location == "bengaluru"'


def test_none_filters_and_extra_expr() -> None:
    assert build_milvus_filter(None) is None
    assert build_milvus_filter(None, extra_expr='source_file == "a.pdf"') == 'source_file == "a.pdf"'
    combined = build_milvus_filter(RetrievalFilters(), extra_expr='chunk_index >= 1')
    assert combined == 'section_type != "header" && (chunk_index >= 1)'