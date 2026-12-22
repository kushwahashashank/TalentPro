from __future__ import annotations

import math
import time
from collections.abc import Sequence
from typing import Any, Protocol, runtime_checkable

from talent_pro.llm.base import clean_env_value

KNOWN_DENSE_DIMENSIONS: dict[str, int] = {
    "Qwen/Qwen3-Embedding-0.6B": 1024,
    "Qwen/Qwen3-Embedding-4B": 2560,
    "Qwen/Qwen3-Embedding-8B": 4096,
    "gemini-embedding-001": 1024,
    "models/gemini-embedding-001": 1024,
}


@runtime_checkable
class DenseEmbedderProtocol(Protocol):
    @property
    def model_name(self) -> str: ...

    @property
    def dimension(self) -> int: ...

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...

    def embed_query(self, query: str) -> list[float]: ...


def _l2_normalize(vector: Sequence[float]) -> list[float]:
    norm = math.sqrt(sum(float(x) * float(x) for x in vector))
    if norm <= 0.0:
        return [float(x) for x in vector]
    return [float(x) / norm for x in vector]


def _validate_dimensions(vectors: Sequence[Sequence[float]], expected_dim: int | None, model_name: str) -> int:
    if not vectors:
        return expected_dim or 0
    target = expected_dim if expected_dim is not None else len(vectors[0])
    for idx, vec in enumerate(vectors):
        if len(vec) != target:
            raise ValueError(
                f"Dense vector dimension mismatch for {model_name}: "
                f"expected {target}, got {len(vec)} at index {idx}"
            )
    return target


class QwenEmbeddings:
    """Lazy-loading dense embedder using Qwen/Qwen3-Embedding-0.6B via sentence-transformers."""

    MODEL_NAME = "Qwen/Qwen3-Embedding-0.6B"
    DIMENSION = 1024

    QUERY_INSTRUCTION = (
        "Given a resume-related search query, retrieve "
        "resume passages that are relevant to the query. "
        "Consider skills, experience, education, projects "
        "and technical qualifications."
    )

    def __init__(
        self,
        model_name: str = MODEL_NAME,
        *,
        dimension: int | None = None,
        batch_size: int = 16,
        query_instruction: str = QUERY_INSTRUCTION,
        show_progress_bar: bool = True,
        device: str | None = None,
    ) -> None:
        self._model_name = model_name
        self._batch_size = batch_size
        self._query_instruction = query_instruction
        self._show_progress_bar = show_progress_bar
        self._device = device
        self._model: Any | None = None
        self._dimension: int | None = dimension or KNOWN_DENSE_DIMENSIONS.get(model_name)

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def dimension(self) -> int:
        if self._dimension is not None:
            return self._dimension

        model = self._load_model()
        size = model.get_sentence_embedding_dimension()
        if isinstance(size, int) and size > 0:
            self._dimension = size
            return size

        probe_vec = self.embed_documents(["dimension probe"])[0]
        self._dimension = len(probe_vec)
        return self._dimension

    def _load_model(self) -> Any:
        if self._model is None:
            from sentence_transformers import SentenceTransformer  # type: ignore[import-not-found]

            print(f"Loading embedding model ({self._model_name})...")
            kwargs: dict[str, Any] = {}
            if self._device:
                kwargs["device"] = self._device
            self._model = SentenceTransformer(self._model_name, **kwargs)
            print("Embedding model loaded successfully!")
        return self._model

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Generate normalized dense embeddings for resume chunks (no instruction prefix)."""
        if not texts:
            return []

        model = self._load_model()
        embeddings = model.encode(
            list(texts),
            batch_size=self._batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=self._show_progress_bar,
        )
        vectors = embeddings.tolist()
        if len(vectors) != len(texts):
            raise RuntimeError(f"Expected {len(texts)} dense vectors, got {len(vectors)}")

        self._dimension = _validate_dimensions(vectors, self._dimension, self._model_name)
        return vectors

    def embed_query(self, query: str) -> list[float]:
        """Generate a normalized dense embedding for a search query with task instruction."""
        model = self._load_model()
        prompt = f"Instruct: {self._query_instruction}\nQuery: {query}"
        embedding = model.encode(
            prompt,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        vector = embedding.tolist()
        self._dimension = _validate_dimensions([vector], self._dimension, self._model_name)
        return vector


class GeminiEmbeddings:
    """Lightweight API-based dense embedder using Google Gemini (`gemini-embedding-001`)."""

    MODEL_NAME = "gemini-embedding-001"
    DIMENSION = 1024

    def __init__(
        self,
        model_name: str = MODEL_NAME,
        *,
        dimension: int | None = DIMENSION,
        batch_size: int = 32,
        api_key: str | None = None,
        max_retries: int = 3,
    ) -> None:
        resolved_key = (api_key or "").strip() or clean_env_value(
            "GEMINI_API_KEY",
            "GOOGLE_API_KEY",
        )
        if not resolved_key:
            raise ValueError(
                "Missing GEMINI_API_KEY (or GOOGLE_API_KEY) required for GeminiEmbeddings."
            )
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1.")

        from google import genai

        self._model_name = model_name
        self._dimension = int(dimension or KNOWN_DENSE_DIMENSIONS.get(model_name, self.DIMENSION))
        self._batch_size = min(batch_size, 100)
        self._max_retries = max_retries
        self._client = genai.Client(api_key=resolved_key)

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def dimension(self) -> int:
        return self._dimension

    def _embed_batch(self, contents: list[str], *, task_type: str) -> list[list[float]]:
        from google.genai import types

        config = types.EmbedContentConfig(
            task_type=task_type,
            output_dimensionality=self._dimension,
        )
        content_items: list[Any] = list(contents)
        last_exc: Exception | None = None
        for attempt in range(self._max_retries + 1):
            try:
                response = self._client.models.embed_content(
                    model=self._model_name,
                    contents=content_items,
                    config=config,
                )
                embeddings = getattr(response, "embeddings", None) or []
                vectors = [_l2_normalize(getattr(emb, "values", [])) for emb in embeddings]
                if len(vectors) != len(contents):
                    raise RuntimeError(
                        f"Expected {len(contents)} Gemini embeddings, got {len(vectors)}"
                    )
                _validate_dimensions(vectors, self._dimension, self._model_name)
                return vectors
            except Exception as exc:
                last_exc = exc
                status = getattr(exc, "status_code", None) or getattr(exc, "code", None)
                msg = str(exc).lower()
                retryable = status in {429, 500, 502, 503, 504} or "429" in msg or "rate" in msg
                if retryable and attempt < self._max_retries:
                    time.sleep(1.5 * (2**attempt))
                    continue
                raise
        raise last_exc or RuntimeError("Gemini embedding request failed.")

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        cleaned = [str(t) for t in texts]
        all_vectors: list[list[float]] = []
        for start in range(0, len(cleaned), self._batch_size):
            batch = cleaned[start : start + self._batch_size]
            all_vectors.extend(self._embed_batch(batch, task_type="RETRIEVAL_DOCUMENT"))
        return all_vectors

    def embed_query(self, query: str) -> list[float]:
        vectors = self._embed_batch([str(query)], task_type="RETRIEVAL_QUERY")
        return vectors[0]


def create_dense_embedder(
    *,
    provider: str = "gemini",
    model_name: str | None = None,
    dimension: int | None = None,
    batch_size: int = 16,
    api_key: str | None = None,
) -> DenseEmbedderProtocol:
    """Instantiate either Gemini API embeddings or local Qwen3 embeddings."""
    selected = (provider or "local").strip().lower()
    if not selected and model_name and "gemini" in model_name.lower():
        selected = "gemini"

    if selected == "gemini":
        resolved_model = (
            model_name
            if model_name and "gemini" in model_name.lower()
            else GeminiEmbeddings.MODEL_NAME
        )
        return GeminiEmbeddings(
            model_name=resolved_model,
            dimension=dimension or GeminiEmbeddings.DIMENSION,
            batch_size=max(batch_size, 32),
            api_key=api_key,
        )

    if selected in {"local", "qwen", "sentence-transformers"}:
        resolved_model = model_name or QwenEmbeddings.MODEL_NAME
        return QwenEmbeddings(
            model_name=resolved_model,
            dimension=dimension,
            batch_size=batch_size,
        )

    raise ValueError(
        f"Unsupported EMBEDDING_PROVIDER '{provider}'. Expected 'gemini' or 'local'."
    )


DenseEmbedder = QwenEmbeddings
