"""Unit tests for GeminiEmbeddings, QwenEmbeddings factory, and embedding config."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest

from talent_pro.config import get_pipeline_settings
from talent_pro.embeddings.dense import (
    GeminiEmbeddings,
    QwenEmbeddings,
    create_dense_embedder,
)


def test_create_dense_embedder_selects_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    gem = create_dense_embedder(provider="gemini")
    assert isinstance(gem, GeminiEmbeddings)
    assert gem.model_name == "gemini-embedding-001"
    assert gem.dimension == 1024

    loc = create_dense_embedder(provider="local")
    assert isinstance(loc, QwenEmbeddings)
    assert loc.model_name == "Qwen/Qwen3-Embedding-0.6B"
    assert loc.dimension == 1024


def test_gemini_embeddings_normalizes_and_uses_task_types(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict] = []

    class _FakeModels:
        def embed_content(self, *, model: str, contents: list[str], config: object):
            calls.append({"model": model, "contents": list(contents), "config": config})
            if len(calls) == 1:
                raise RuntimeError("429 rate limit")
            vectors = [[3.0, 4.0] + [0.0] * 1022 for _ in contents]
            return SimpleNamespace(
                embeddings=[SimpleNamespace(values=v) for v in vectors]
            )

    monkeypatch.setattr("time.sleep", lambda _: None)
    emb = GeminiEmbeddings(api_key="test-key", batch_size=2, dimension=1024)
    emb._client = SimpleNamespace(models=_FakeModels())

    doc_vecs = emb.embed_documents(["doc one", "doc two", "doc three"])
    assert len(doc_vecs) == 3
    assert len(doc_vecs[0]) == 1024
    # [3, 4, 0...] L2-normalized -> [0.6, 0.8, 0...]
    assert doc_vecs[0][0] == pytest.approx(0.6)
    assert doc_vecs[0][1] == pytest.approx(0.8)
    assert math.isclose(sum(x * x for x in doc_vecs[0]), 1.0, rel_tol=1e-6)
    assert calls[1]["config"].task_type == "RETRIEVAL_DOCUMENT"
    assert calls[1]["config"].output_dimensionality == 1024

    q_vec = emb.embed_query("react js developer")
    assert len(q_vec) == 1024
    assert calls[-1]["config"].task_type == "RETRIEVAL_QUERY"


def test_gemini_embeddings_requires_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        GeminiEmbeddings()


def test_config_respects_embedding_provider_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    get_pipeline_settings.cache_clear()
    try:
        monkeypatch.setattr("talent_pro.config.load_dotenv", lambda *args, **kwargs: False)
        monkeypatch.delenv("DENSE_EMBEDDING_MODEL", raising=False)
        monkeypatch.setenv("EMBEDDING_PROVIDER", "local")
        local_cfg = get_pipeline_settings()
        assert local_cfg.embeddings.provider == "local"
        assert local_cfg.embeddings.dense_model == "Qwen/Qwen3-Embedding-0.6B"

        get_pipeline_settings.cache_clear()
        monkeypatch.setenv("EMBEDDING_PROVIDER", "gemini")
        gem_cfg = get_pipeline_settings()
        assert gem_cfg.embeddings.provider == "gemini"
        assert gem_cfg.embeddings.dense_model == "gemini-embedding-001"
        assert gem_cfg.embeddings.dense_dimension == 1024
    finally:
        get_pipeline_settings.cache_clear()
