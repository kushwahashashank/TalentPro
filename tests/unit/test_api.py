"""Offline unit tests for FastAPI routes."""

from __future__ import annotations

from types import SimpleNamespace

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