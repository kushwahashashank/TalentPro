"""Unit tests for SupabaseResumeStore and API resume storage integration."""

from __future__ import annotations

import json
import threading
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient

from talent_pro.api.deps import get_services
from talent_pro.api.main import create_app
from talent_pro.config import SupabaseSettings, get_pipeline_settings
from talent_pro.storage import StoredResumeRecord, SupabaseResumeStore


def test_supabase_store_upload_sign_and_delete() -> None:
    calls: list[tuple[str, str]] = []
    db_rows: dict[str, dict] = {}
    objects: dict[str, bytes] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        calls.append((request.method, path))

        if request.method == "GET" and path == "/rest/v1/candidate_resumes":
            cid_param = request.url.params.get("candidate_id", "")
            if cid_param.startswith("eq."):
                cid = cid_param[3:]
                row = db_rows.get(cid)
                return httpx.Response(200, json=[row] if row else [])
            return httpx.Response(200, json=list(db_rows.values()))

        if request.method == "POST" and path.startswith("/storage/v1/object/sign/resumes/"):
            obj_key = path[len("/storage/v1/object/sign/resumes/") :]
            return httpx.Response(
                200,
                json={"signedURL": f"/object/sign/resumes/{obj_key}?token=abc123"},
            )

        if request.method == "POST" and path.startswith("/storage/v1/object/resumes/"):
            obj_key = path[len("/storage/v1/object/resumes/") :]
            objects[obj_key] = request.content
            return httpx.Response(200, json={"Key": f"resumes/{obj_key}"})

        if request.method == "POST" and path == "/rest/v1/candidate_resumes":
            row = json.loads(request.content.decode("utf-8"))
            db_rows[row["candidate_id"]] = row
            return httpx.Response(201, text="")

        if request.method == "DELETE" and path.startswith("/storage/v1/object/resumes/"):
            obj_key = path[len("/storage/v1/object/resumes/") :]
            objects.pop(obj_key, None)
            return httpx.Response(200, json={})

        if request.method == "DELETE" and path == "/rest/v1/candidate_resumes":
            cid = request.url.params.get("candidate_id", "")[3:]
            db_rows.pop(cid, None)
            return httpx.Response(204, text="")

        return httpx.Response(404, json={"error": "unhandled", "path": path})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    store = SupabaseResumeStore(
        SupabaseSettings(
            url="https://example.supabase.co",
            service_role_key="sb_secret_test",
            storage_bucket="resumes",
        ),
        client=client,
    )

    rec = store.upload_resume(
        candidate_id="cand-1",
        source_file="Aarav Sharma.pdf",
        file_bytes=b"%PDF-1.4 fake",
        file_hash="abcdef1234567890",
        content_hash="11112222",
        candidate_name="Aarav Sharma",
    )
    assert rec.storage_path == "cand-1/abcdef123456_Aarav_Sharma.pdf"
    assert rec.storage_path in objects
    assert store.list_stored_candidate_ids(["cand-1", "cand-2"]) == {"cand-1"}

    signed = store.create_signed_url("cand-1")
    assert signed is not None
    _, url = signed
    assert url == "https://example.supabase.co/storage/v1/object/sign/resumes/cand-1/abcdef123456_Aarav_Sharma.pdf?token=abc123"

    signed_dl = store.create_signed_url("cand-1", download=True)
    assert signed_dl is not None
    assert signed_dl[1].endswith("token=abc123&download=Aarav%20Sharma.pdf")

    assert store.delete_resume("cand-1") is True
    assert store.get_resume_record("cand-1") is None
    assert objects == {}


def test_api_resume_download_and_delete_integration() -> None:
    deleted_from_store: list[str] = []

    class _FakeRepo:
        collection_name = "test_resumes"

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
                    "skills": ["python"],
                    "skills_display": ["Python"],
                    "extraction_source": "llm",
                    "chunk_count": 3,
                }
            ]

        def find_by_candidate_id(self, candidate_id: str) -> dict | None:
            return {"candidate_id": candidate_id} if candidate_id == "cand-1" else None

        def delete_candidate(self, candidate_id: str) -> None:
            return None

    class _FakeStore:
        def list_stored_candidate_ids(self, ids) -> set[str]:
            return {"cand-1"}

        def create_signed_url(self, candidate_id: str, *, download: bool = False):
            if candidate_id != "cand-1":
                return None
            rec = StoredResumeRecord(
                candidate_id="cand-1",
                candidate_name="Dev A",
                source_file="dev_a.pdf",
                storage_bucket="resumes",
                storage_path="cand-1/abc_dev_a.pdf",
                mime_type="application/pdf",
                size_bytes=1234,
                file_hash="abc",
                content_hash="def",
            )
            url = "https://example.supabase.co/storage/v1/object/sign/resumes/cand-1/abc_dev_a.pdf?token=xyz"
            if download:
                url += "&download=dev_a.pdf"
            return rec, url

        def delete_resume(self, candidate_id: str) -> bool:
            deleted_from_store.append(candidate_id)
            return True

    app = create_app()
    fake_services = SimpleNamespace(
        settings=SimpleNamespace(
            embeddings=SimpleNamespace(dense_model="gemini-embedding-001"),
            supabase=SimpleNamespace(signed_url_ttl_seconds=3600),
        ),
        repository=_FakeRepo(),
        retriever=SimpleNamespace(),
        dense_embedder=None,
        sparse_embedder=None,
        resume_store=_FakeStore(),
        embed_lock=threading.Lock(),
    )
    app.dependency_overrides[get_services] = lambda: fake_services
    client = TestClient(app)

    listed = client.get("/candidates").json()
    assert listed["candidates"][0]["has_resume_file"] is True

    link_res = client.get("/candidates/cand-1/resume")
    assert link_res.status_code == 200
    assert link_res.json()["download_url"].endswith("token=xyz")
    dl_res = client.get("/candidates/cand-1/resume?download=true")
    assert dl_res.status_code == 200
    assert dl_res.json()["download_url"].endswith("token=xyz&download=dev_a.pdf")
    redir_res = client.get("/candidates/cand-1/resume?redirect=true", follow_redirects=False)
    assert redir_res.status_code == 302
    assert redir_res.headers["location"].endswith("token=xyz")
    assert client.get("/candidates/missing/resume").status_code == 404

    del_res = client.delete("/candidates/cand-1")
    assert del_res.status_code == 200
    assert deleted_from_store == ["cand-1"]


def test_supabase_settings_parsing(monkeypatch: pytest.MonkeyPatch) -> None:
    get_pipeline_settings.cache_clear()
    try:
        monkeypatch.setattr("talent_pro.config.load_dotenv", lambda *a, **kw: False)
        monkeypatch.setenv("SUPABASE_URL", "https://proj.supabase.co/")
        monkeypatch.setenv("SUPABASE_SERVICE_ROLE_KEY", "sb_secret_123")
        monkeypatch.setenv("SUPABASE_STORAGE_BUCKET", "resumes")
        cfg = get_pipeline_settings()
        assert cfg.supabase.enabled is True
        assert cfg.supabase.url == "https://proj.supabase.co"
        assert cfg.supabase.storage_bucket == "resumes"
    finally:
        get_pipeline_settings.cache_clear()
