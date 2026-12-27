"""Unit tests for pre-ingestion resume validation across validator and pipeline."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from talent_pro.ingestion.cleaner import clean_text
from talent_pro.ingestion.loaders import load_resume
from talent_pro.ingestion.pipeline import ResumeIngestionPipeline
from talent_pro.ingestion.resume_validator import validate_is_resume


def test_valid_resume_passes_heuristically() -> None:
    text = (
        "Ananya Verma\n"
        "ananya.verma@example.com | +91-9811122233 | Bengaluru, India\n\n"
        "SUMMARY\n"
        "Backend engineer with 4 years of experience building Python and FastAPI microservices.\n\n"
        "SKILLS\n"
        "Python, FastAPI, PostgreSQL, Docker, Kubernetes, Redis\n\n"
        "EXPERIENCE\n"
        "Senior Backend Engineer | CloudScale | 2022 - Present\n"
        "- Designed distributed APIs serving 10k req/s.\n\n"
        "EDUCATION\n"
        "B.Tech in Computer Science, NIT Trichy (2016 - 2020)\n"
    )
    res = validate_is_resume(text)
    assert res.is_resume is True
    assert res.document_type == "resume"
    assert res.source == "heuristic"


def test_sample_resumes_in_repo_pass_validation() -> None:
    resumes_dir = Path(__file__).resolve().parents[2] / "data" / "raw" / "resumes"
    sample_files = [
        p for p in sorted(resumes_dir.iterdir()) if p.is_file() and not p.name.startswith(".")
    ]
    assert sample_files, "Expected sample resumes in data/raw/resumes"
    for path in sample_files:
        cleaned = clean_text(load_resume(path).text)
        res = validate_is_resume(cleaned)
        assert res.is_resume is True, f"{path.name} unexpectedly rejected: {res}"


def test_sample_job_descriptions_in_repo_are_rejected() -> None:
    jd_dir = Path(__file__).resolve().parents[2] / "data" / "raw" / "job_descriptions"
    jd_files = [p for p in sorted(jd_dir.iterdir()) if p.is_file() and not p.name.startswith(".")]
    assert jd_files, "Expected sample JDs in data/raw/job_descriptions"
    for path in jd_files:
        cleaned = clean_text(load_resume(path).text)
        res = validate_is_resume(cleaned)
        assert res.is_resume is False, f"{path.name} unexpectedly accepted: {res}"


@pytest.mark.parametrize(
    ("doc_text", "expected_type"),
    [
        ("Hello world, short note.", "too_short"),
        (
            "INVOICE #INV-2026-0041\n"
            "Bill To: Acme Corp\n"
            "Ship To: Acme Warehouse\n"
            "Item: Cloud Consulting Services - 40 hours @ $150/hr\n"
            "Subtotal: $6,000.00\n"
            "Tax: $540.00\n"
            "Amount Due: $6,540.00\n"
            "Payment Terms: Net 30 days. Please remit payment via ACH transfer.",
            "non_resume",
        ),
        (
            "import os\n"
            "import sys\n"
            "from pathlib import Path\n\n"
            "class ServiceRunner:\n"
            "    def __init__(self, root: Path) -> None:\n"
            "        self.root = root\n\n"
            "    def run(self) -> int:\n"
            "        return 0\n",
            "source_code",
        ),
        (
            "About the Role\n"
            "We are looking for a Senior Backend Engineer to join our platform team.\n"
            "Key Responsibilities:\n"
            "- Build scalable REST APIs in Python and FastAPI.\n"
            "Required Qualifications:\n"
            "- 5+ years of experience with distributed systems and PostgreSQL.\n"
            "Nice to have: Kubernetes, Terraform.\n"
            "Salary range: $150,000 - $180,000. Equal opportunity employer. Apply now!",
            "job_description",
        ),
    ],
)
def test_non_resume_documents_are_rejected(doc_text: str, expected_type: str) -> None:
    res = validate_is_resume(doc_text)
    assert res.is_resume is False
    assert res.document_type == expected_type


def test_borderline_document_consults_llm_when_provided() -> None:
    borderline = (
        "Engineering Portfolio and Background\n"
        "Worked on distributed storage engines, consensus protocols, and automated benchmarking.\n"
        "Built high-throughput telemetry pipelines using Rust, Go, Kafka, and PostgreSQL.\n"
        "Collaborated across product and infrastructure teams to improve reliability."
    )

    class _RejectLLM:
        def generate_json(self, system_prompt: str, user_prompt: str) -> dict:
            return {
                "is_resume": False,
                "document_type": "portfolio_article",
                "reason": "General narrative without employment history or candidate details.",
            }

    res = validate_is_resume(borderline, llm_client=_RejectLLM())
    assert res.is_resume is False
    assert res.source == "llm"
    assert res.document_type == "portfolio_article"


def test_llm_failure_falls_back_to_heuristics() -> None:
    borderline = (
        "General article about software engineering practices and cloud architecture.\n"
        "Teams adopt microservices, observability, and continuous delivery pipelines.\n"
        "This essay explores trade-offs between monoliths and service-oriented systems."
    )

    class _BrokenLLM:
        def generate_json(self, prompt: str, *, system_prompt: str | None = None, temperature: float = 0.0):
            raise RuntimeError("API unavailable")

    res = validate_is_resume(borderline, llm_client=_BrokenLLM())
    assert res.is_resume is False
    assert res.source == "heuristic"


def test_pipeline_rejects_non_resume_before_vector_db_or_storage_writes(tmp_path: Path) -> None:
    invoice_path = tmp_path / "invoice_march.txt"
    invoice_path.write_text(
        "TAX INVOICE #1042\n"
        "Bill To: Beta Technologies Pvt Ltd\n"
        "Description: Annual Cloud Infrastructure Support\n"
        "Subtotal: $4,200.00\n"
        "Amount Due: $4,200.00\n"
        "Payment Terms: Due upon receipt. Thank you for your business.",
        encoding="utf-8",
    )

    class _ExplodingRepo:
        enable_hybrid = True

        def find_by_content_hash(self, *args, **kwargs):
            raise AssertionError("Vector DB must not be queried for non-resume uploads.")

        def find_by_candidate_id(self, *args, **kwargs):
            raise AssertionError("Vector DB must not be queried for non-resume uploads.")

        def delete_source_file(self, *args, **kwargs):
            raise AssertionError("Vector DB must not be modified for non-resume uploads.")

        def delete_candidate(self, *args, **kwargs):
            raise AssertionError("Vector DB must not be modified for non-resume uploads.")

        def upsert_chunks(self, *args, **kwargs):
            raise AssertionError("Vector DB must not receive chunks from non-resume uploads.")

    class _ExplodingStore:
        def upload_resume(self, *args, **kwargs):
            raise AssertionError("Supabase storage must not store non-resume uploads.")

    class _ExplodingDense:
        def embed_documents(self, *args, **kwargs):
            raise AssertionError("Dense embedder must not run for non-resume uploads.")

    pipeline = ResumeIngestionPipeline(
        repository=_ExplodingRepo(),  # type: ignore[arg-type]
        dense_embedder=_ExplodingDense(),  # type: ignore[arg-type]
        resume_store=_ExplodingStore(),  # type: ignore[arg-type]
        llm_client=None,
    )
    result = pipeline.ingest_file(invoice_path, dry_run=False)

    assert result.status == "rejected"
    assert result.chunk_count == 0
    assert result.resume_stored is False
    assert result.error is not None
    assert "does not appear to be a resume" in result.error
