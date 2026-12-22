"""Unit tests for candidate metadata extraction, including remote location handling."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from talent_pro.ingestion.metadata_extractor import CandidateMetadata, extract_metadata
from talent_pro.ingestion.pipeline import ResumeIngestionPipeline


class _StubLLM:
    def __init__(self, payload: dict[str, Any]) -> None:
        self._payload = payload
        self.last_prompt: str = ""

    def generate_json(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        temperature: float = 0.0,
    ) -> dict[str, Any]:
        self.last_prompt = prompt
        return dict(self._payload)


def test_extract_metadata_preserves_remote_from_llm_and_updates_prompt() -> None:
    llm = _StubLLM(
        {
            "full_name": "Abhishek Kumar",
            "email": "abhishek@example.com",
            "location": "Remote",
            "total_years_exp": 1.8,
            "seniority_level": "mid",
            "skills": ["TypeScript", "JavaScript", "SQL", "Node.js", "Express", "REST API"],
        }
    )
    meta = extract_metadata(
        "Abhishek Kumar\nRemote | abhishek@example.com\n1.8 years of experience\nTypeScript, Node.js, Express",
        llm_client=llm,
    )

    assert meta.location == "Remote"
    assert '"Remote"' in llm.last_prompt


@pytest.mark.parametrize(
    ("raw_loc", "expected"),
    [
        ("remote", "Remote"),
        ("REMOTE", "Remote"),
        ("Work from home", "Remote"),
        ("WFH", "Remote"),
        ("Fully Remote", "Remote"),
        ("Bengaluru, India", "Bengaluru, India"),
        ("[City, State]", "[City, State]"),
        ("N/A", None),
    ],
)
def test_candidate_metadata_location_normalization(raw_loc: str, expected: str | None) -> None:
    model = CandidateMetadata(location=raw_loc)
    assert model.location == expected


@pytest.mark.parametrize(
    ("resume_text", "expected_location"),
    [
        (
            "Abhishek Kumar\nBackend Engineer | Remote\nabhishek@example.com | +91-9876543210\n"
            "SUMMARY\n1.8 years of experience with TypeScript, Node.js, Express.",
            "Remote",
        ),
        (
            "Abhishek Kumar\nLocation: Remote | Email: abhishek@example.com\n"
            "EXPERIENCE\nBackend Developer with TypeScript and Express.",
            "Remote",
        ),
        (
            "Abhishek Kumar\nabhishek@example.com\n"
            "EXPERIENCE\nSoftware Developer | Acme Corp | Remote | Jan 2024 - Present\n"
            "Built REST APIs using Node.js and Express.",
            "Remote",
        ),
        (
            "Abhishek Kumar\nabhishek@example.com\n"
            "EXPERIENCE\nSoftware Developer - Acme Corp (Remote)\n"
            "Built REST APIs using Node.js and SQL.",
            "Remote",
        ),
        (
            "Abhishek Kumar\nLocation: Bengaluru, India | Work Mode: Remote\n"
            "EXPERIENCE\nBuilt REST APIs using Node.js and Express.",
            "Bengaluru, India",
        ),
    ],
)
def test_extract_metadata_backfills_location_when_llm_returns_null(
    resume_text: str,
    expected_location: str,
) -> None:
    llm = _StubLLM(
        {
            "full_name": "Abhishek Kumar",
            "location": None,
            "total_years_exp": 1.8,
            "seniority_level": "mid",
            "skills": ["TypeScript", "Node.js", "Express", "REST API"],
        }
    )
    meta = extract_metadata(resume_text, llm_client=llm)
    assert meta.location == expected_location

    heuristic_meta = extract_metadata(resume_text, llm_client=None)
    assert heuristic_meta.location == expected_location


def test_extract_metadata_does_not_overwrite_llm_city_with_remote_in_body() -> None:
    llm = _StubLLM(
        {
            "full_name": "Varun Khandelwal",
            "location": "Bengaluru, India",
            "seniority_level": "mid",
            "skills": ["Rust", "Solidity"],
        }
    )
    resume_text = (
        "Varun Khandelwal\nBengaluru, India\n"
        "EXPERIENCE\nOrbitWeb3 | Remote | 2021 - 2023\n"
    )
    meta = extract_metadata(resume_text, llm_client=llm)
    assert meta.location == "Bengaluru, India"


def test_extract_metadata_ignores_remote_prose_and_placeholders() -> None:
    resume_text = (
        "Jane Doe\nLocation: [City, State]\njane@example.com\n"
        "EXPERIENCE\nBuilt remote monitoring pipelines and collaborated with remote teams using Git remote."
    )
    meta = extract_metadata(resume_text, llm_client=None)
    assert meta.location is None


def test_pipeline_dry_run_persists_remote_location_in_payload(tmp_path: Path) -> None:
    resume_path = tmp_path / "Abhishek_Resume.txt"
    resume_path.write_text(
        "Abhishek Kumar\n"
        "Backend Developer | Remote\n"
        "abhishek@example.com | +91-9876543210\n\n"
        "SUMMARY\n"
        "Mid-level backend engineer with 1.8 years of experience in TypeScript, JavaScript, SQL, Node.js, Express, and REST APIs.\n\n"
        "EXPERIENCE\n"
        "Software Engineer | Acme Labs | Remote | 2024 - Present\n"
        "- Built REST API services in TypeScript, Node.js, Express, and PostgreSQL.\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "processed"
    llm = _StubLLM(
        {
            "full_name": "Abhishek Kumar",
            "email": "abhishek@example.com",
            "location": None,
            "total_years_exp": 1.8,
            "seniority_level": "mid",
            "skills": ["TypeScript", "JavaScript", "SQL", "Node.js", "Express", "REST API"],
        }
    )

    pipeline = ResumeIngestionPipeline(llm_client=llm)
    result = pipeline.ingest_file(resume_path, dry_run=True, output_dir=out_dir)

    assert result.status == "dry_run"
    assert result.dry_run_path is not None
    payload_text = Path(result.dry_run_path).read_text(encoding="utf-8")
    assert '"location": "Remote"' in payload_text
