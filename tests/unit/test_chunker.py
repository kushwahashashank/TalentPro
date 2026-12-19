from __future__ import annotations

import pytest

from talent_pro.ingestion.chunker import (
    _detect_section_heading,
    _normalize_heading_key,
    split_into_sections,
)


def test_normalize_heading_key_strips_numeric_prefix() -> None:
    assert (
        _normalize_heading_key("03 SELECTED PYTHON & DATA ENGINEERING PROJECTS")
        == "selected python & data engineering projects"
    )
    assert _normalize_heading_key("01 PROFESSIONAL SUMMARY") == "professional summary"


@pytest.mark.parametrize(
    ("raw_line", "expected_section"),
    [
        ("01 PROFESSIONAL SUMMARY", "summary"),
        ("02 CORE TECHNICAL CAPABILITY", "skills"),
        ("Core Technical Capabilities", "skills"),
        ("Core Capabilities", "skills"),
        ("Technical Capability", "skills"),
        ("Technical Capabilities", "skills"),
        ("03 SELECTED PYTHON & DATA ENGINEERING PROJECTS", "projects"),
        ("04 RELEVANT EXPERIENCE", "experience"),
        ("05 EDUCATION", "education"),
    ],
)
def test_detect_section_heading_matches_numbered_and_six_word_ampersand(
    raw_line: str,
    expected_section: str,
) -> None:
    detected = _detect_section_heading(raw_line)
    assert detected is not None
    section, display_heading = detected
    assert section == expected_section
    assert display_heading


def test_detect_section_heading_rejects_long_prose_lines() -> None:
    long_line = (
        "03 Selected Python And Data Engineering Projects Built For Enterprise Cloud Teams"
    )
    assert _detect_section_heading(long_line) is None


def test_split_into_sections_numbered_resume_layout() -> None:
    resume = "\n".join(
        [
            "Jane Doe",
            "jane.doe@example.com | Bengaluru, India",
            "01 PROFESSIONAL SUMMARY",
            "Python backend engineer with 3 years building APIs and ETL pipelines.",
            "02 CORE TECHNICAL CAPABILITY",
            "Python, FastAPI, PostgreSQL, SQL, Docker, pytest",
            "03 SELECTED PYTHON & DATA ENGINEERING PROJECTS",
            "FastAPI Service: Built REST APIs with SQLAlchemy and Pydantic.",
            "Data Quality Pipeline: Validated CSV and JSON datasets in Python.",
            "04 RELEVANT EXPERIENCE",
            "Software Engineer at Example Corp (2023 - Present)",
            "Built automated testing workflows and optimized SQL queries.",
            "05 EDUCATION",
            "B.Tech in Computer Science, Example University (2022)",
        ]
    )

    sections = split_into_sections(resume)
    assert [sec.section for sec in sections] == [
        "header",
        "summary",
        "skills",
        "projects",
        "experience",
        "education",
    ]
    assert sections[3].heading == "03 SELECTED PYTHON & DATA ENGINEERING PROJECTS"