"""Unit tests for the TalentPro project-scope guard across RAG, API, and CLI."""

from __future__ import annotations

import importlib.util
import json
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from talent_pro.api.deps import get_services
from talent_pro.api.main import create_app
from talent_pro.rag.scope import (
    OUT_OF_SCOPE_MESSAGE,
    PROJECT_CAPABILITIES,
    check_query_scope,
)


@pytest.mark.parametrize(
    "query",
    [
        "How are you",
        "How are you doing today?",
        "Hello!",
        "Hi there",
        "What can you do?",
        "Tell me a joke",
        "What is the capital of France?",
        "Write a poem about autumn",
        "Explain how Kubernetes pods work",
        "How do I write a React hook?",
        "Write a Python script to scrape a website",
    ],
)
def test_out_of_scope_queries_are_rejected(query: str) -> None:
    res = check_query_scope(query)
    assert res.in_scope is False
    assert res.message == OUT_OF_SCOPE_MESSAGE
    assert res.capabilities == PROJECT_CAPABILITIES


@pytest.mark.parametrize(
    "query",
    [
        "reactJS developer",
        "react js developer",
        "React JS",
        "Python, FastAPI, PostgreSQL",
        "Senior Python Backend Engineer\nLocation: Bengaluru, India\nRequirements:\n- 3+ years Python",
        "Looking for candidates with 2+ years in Kubernetes and Docker",
        "Find me a frontend engineer who knows TypeScript and Next.js",
        "Elixir, Haskell",
    ],
)
def test_in_scope_talent_and_jd_queries_are_allowed(query: str) -> None:
    res = check_query_scope(query)
    assert res.in_scope is True


def test_ambiguous_query_consults_llm_when_provided() -> None:
    class _ScopeLLM:
        def generate_json(self, system_prompt: str, user_prompt: str) -> dict:
            return {"in_scope": False, "reason": "general trivia question"}

    res = check_query_scope("Tell me something interesting about space exploration", llm_client=_ScopeLLM())
    assert res.in_scope is False
    assert res.source == "llm"
    assert res.capabilities == PROJECT_CAPABILITIES


def test_match_endpoint_blocks_out_of_scope_without_retrieval() -> None:
    class _ExplodingRetriever:
        def search_candidates(self, *args, **kwargs):
            raise AssertionError("Retriever must not be called for out-of-scope queries.")

    app = create_app()
    fake_services = SimpleNamespace(
        settings=SimpleNamespace(
            embeddings=SimpleNamespace(dense_model="Qwen/Qwen3-Embedding-0.6B")
        ),
        repository=SimpleNamespace(collection_name="test_resumes"),
        retriever=_ExplodingRetriever(),
        dense_embedder=None,
        sparse_embedder=None,
        embed_lock=threading.Lock(),
    )
    app.dependency_overrides[get_services] = lambda: fake_services
    client = TestClient(app)

    res = client.post(
        "/match",
        json={"jd_text": "How are you", "top_k": 5, "heuristic_only": True},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["in_scope"] is False
    assert body["applied_stage"] == "out_of_scope"
    assert body["evaluations"] == []
    assert body["scope_message"] == OUT_OF_SCOPE_MESSAGE
    assert body["capabilities"] == list(PROJECT_CAPABILITIES)


def test_cli_match_candidates_handles_out_of_scope_immediately(capsys: pytest.CaptureFixture[str]) -> None:
    script_path = Path(__file__).resolve().parents[2] / "scripts" / "match_candidates.py"
    spec = importlib.util.spec_from_file_location("talent_pro_match_candidates", script_path)
    assert spec and spec.loader
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)

    rc = cli.main(["--jd", "How are you", "--heuristic-only", "--json"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["in_scope"] is False
    assert out["evaluations"] == []
    assert out["scope_message"] == OUT_OF_SCOPE_MESSAGE
    assert len(out["capabilities"]) == len(PROJECT_CAPABILITIES)
