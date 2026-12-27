"""Offline unit tests for FastAPI routes."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from talent_pro.api.deps import get_services
from talent_pro.api.main import create_app
from talent_pro.retrieval.aggregator import CandidateMatch, ChunkMatch
from talent_pro.retrieval.hybrid_search import RetrievalResult


class _FakeRepo:
    collection_name = "test_resumes"

    def count_points(self) -> int:
        return 12

    def list_candidate_summaries(self) -> list[dict]:
        return [
            {
                "candidate_id": "cand-1",
                "candidate_name": "Dev A",
                "source_file": "dev_a.pdf",
                "email": "dev@example.com",
                "location_display": "Bengaluru, India",
                "seniority_level": "mid",
                "years_experience": 3.0,
                "has_years_experience": True,
                "skills": ["python", "fastapi"],
                "skills_display": ["Python", "FastAPI"],
                "extraction_source": "llm",
                "chunk_count": 4,
            }
        ]

    def find_by_candidate_id(self, candidate_id: str) -> dict | None:
        return {"candidate_id": candidate_id} if candidate_id == "cand-1" else None

    def delete_candidate(self, candidate_id: str) -> None:
        return None


class _FakeRetriever:
    def search_candidates(
        self, query: str, *, top_k: int = 5, filters: object = None
    ) -> RetrievalResult:
        cand = CandidateMatch(
            candidate_id="cand-1",
            score=0.048,
            best_chunk_score=0.048,
            candidate_name="Dev A",
            source_file="dev_a.pdf",
            email="dev@example.com",
            location="bengaluru",
            location_display="Bengaluru, India",
            seniority_level="mid",
            years_experience=3.0,
            has_years_experience=True,
            skills=("python", "fastapi"),
            skills_display=("Python", "FastAPI"),
            extraction_source="llm",
            matched_sections=("experience",),
            matched_chunks=(
                ChunkMatch(
                    chunk_id="cand-1:0",
                    chunk_index=0,
                    section_type="experience",
                    raw_score=0.048,
                    weighted_score=0.048,
                    text="Built FastAPI services in Python for production analytics.",
                    char_len=58,
                ),
            ),
            total_matched_chunks=1,
        )
        return RetrievalResult(
            query=query,
            filter_expr=None,
            rrf_k=60,
            chunk_limit=20,
            total_chunks_retrieved=1,
            candidates=(cand,),
        )


def _make_client() -> TestClient:
    import threading

    app = create_app()
    fake_services = SimpleNamespace(
        settings=SimpleNamespace(
            embeddings=SimpleNamespace(dense_model="Qwen/Qwen3-Embedding-0.6B")
        ),
        repository=_FakeRepo(),
        retriever=_FakeRetriever(),
        dense_embedder=None,
        sparse_embedder=None,
        embed_lock=threading.Lock(),
    )
    app.dependency_overrides[get_services] = lambda: fake_services
    return TestClient(app)


def test_health_and_ready() -> None:
    client = _make_client()
    assert client.get("/health").json() == {"status": "ok", "collection": "test_resumes"}
    ready = client.get("/ready").json()
    assert ready["status"] == "ready"
    assert ready["indexed_chunks"] == 12


def test_candidates_list_and_delete() -> None:
    client = _make_client()
    res = client.get("/candidates").json()
    assert res["total_candidates"] == 1
    assert res["candidates"][0]["skills_display"] == ["Python", "FastAPI"]
    assert client.delete("/candidates/cand-1").status_code == 200
    assert client.delete("/candidates/missing").status_code == 404


def test_match_heuristic_only() -> None:
    client = _make_client()
    res = client.post(
        "/match",
        json={
            "jd_text": "Python Backend Engineer\nRequirements:\n- Python, FastAPI",
            "top_k": 3,
            "heuristic_only": True,
        },
    )
    assert res.status_code == 200
    body = res.json()
    assert body["evaluations"][0]["candidate_id"] == "cand-1"
    assert body["explanation_source"] == "heuristic_fallback"


def test_ingest_rejects_bad_extension() -> None:
    client = _make_client()
    res = client.post(
        "/ingest",
        files={"file": ("resume.exe", b"nope", "application/octet-stream")},
    )
    assert res.status_code == 400


def test_ingest_rejects_oversize_file() -> None:
    client = _make_client()
    oversize_bytes = b"a" * (int(2.5 * 1024 * 1024) + 1)
    res = client.post(
        "/ingest",
        files={"file": ("big_resume.pdf", oversize_bytes, "application/pdf")},
    )
    assert res.status_code == 413
    assert "2.5 MB" in res.json()["detail"]


def test_ingest_rejects_non_resume_file_before_vector_db() -> None:
    import threading

    class _ExplodingIngestRepo(_FakeRepo):
        enable_hybrid = True

        def find_by_content_hash(self, *args, **kwargs):
            raise AssertionError("Repository must not be called for non-resume files.")

        def upsert_chunks(self, *args, **kwargs):
            raise AssertionError("Vector DB upsert must not run for non-resume files.")

    app = create_app()
    fake_services = SimpleNamespace(
        settings=SimpleNamespace(
            embeddings=SimpleNamespace(
                provider="local",
                dense_model="Qwen/Qwen3-Embedding-0.6B",
                dense_dimension=1024,
                batch_size=8,
            ),
            ingestion=SimpleNamespace(candidate_id_mode="email_or_name"),
            chunking={},
            zilliz=SimpleNamespace(upsert_batch_size=32),
        ),
        repository=_ExplodingIngestRepo(),
        retriever=_FakeRetriever(),
        dense_embedder=None,
        sparse_embedder=None,
        resume_store=None,
        embed_lock=threading.Lock(),
    )
    app.dependency_overrides[get_services] = lambda: fake_services
    client = TestClient(app)

    invoice_bytes = (
        b"INVOICE #9001\n"
        b"Bill To: Example Client LLC\n"
        b"Subtotal: $1,200.00\n"
        b"Amount Due: $1,200.00\n"
        b"Payment Terms: Net 15 days. Thank you for your business."
    )
    res = client.post(
        "/ingest",
        data={"provider": "heuristic"},
        files={"file": ("invoice.txt", invoice_bytes, "text/plain")},
    )
    assert res.status_code == 422
    assert "does not appear to be a resume" in res.json()["detail"]


def test_ollama_blocked_in_demo_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    from talent_pro.llm.base import LLMClientError
    from talent_pro.llm.factory import create_llm_client

    monkeypatch.setenv("DISABLE_OLLAMA", "true")
    with pytest.raises(LLMClientError, match="disabled in demo mode"):
        create_llm_client("ollama")

    client = _make_client()
    match_res = client.post(
        "/match",
        json={
            "jd_text": "Python Backend Engineer",
            "provider": "ollama",
            "heuristic_only": False,
        },
    )
    assert match_res.status_code == 400
    assert "demo mode" in match_res.json()["detail"]

    ingest_res = client.post(
        "/ingest",
        data={"provider": "ollama"},
        files={"file": ("resume.txt", b"Python developer resume text", "text/plain")},
    )
    assert ingest_res.status_code == 400
    assert "demo mode" in ingest_res.json()["detail"]

    # heuristic_only=True bypasses provider selection safely even if provider="ollama".
    heuristic_res = client.post(
        "/match",
        json={
            "jd_text": "Python Backend Engineer\nRequirements:\n- Python, FastAPI",
            "provider": "ollama",
            "heuristic_only": True,
        },
    )
    assert heuristic_res.status_code == 200


def test_ollama_blocked_when_demo_readonly_set(monkeypatch: pytest.MonkeyPatch) -> None:
    from talent_pro.llm.factory import is_ollama_disabled

    monkeypatch.delenv("DISABLE_OLLAMA", raising=False)
    monkeypatch.delenv("DEMO_READONLY", raising=False)
    assert is_ollama_disabled() is False

    monkeypatch.setenv("DEMO_READONLY", "true")
    assert is_ollama_disabled() is True