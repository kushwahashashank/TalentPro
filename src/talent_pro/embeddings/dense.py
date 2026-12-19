from __future__ import annotations

from collections.abc import Sequence
from typing import Any

KNOWN_DENSE_DIMENSIONS: dict[str, int] = {
    "Qwen/Qwen3-Embedding-0.6B": 1024,
    "Qwen/Qwen3-Embedding-4B": 2560,
    "Qwen/Qwen3-Embedding-8B": 4096,
}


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
            from sentence_transformers import SentenceTransformer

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

        self._validate_dimensions(vectors)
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
        self._validate_dimensions([vector])
        return vector

    def _validate_dimensions(self, vectors: Sequence[Sequence[float]]) -> None:
        if not vectors:
            return
        if self._dimension is None:
            self._dimension = len(vectors[0])
        for idx, vec in enumerate(vectors):
            if len(vec) != self._dimension:
                raise ValueError(
                    f"Dense vector dimension mismatch for {self._model_name}: "
                    f"expected {self._dimension}, got {len(vec)} at index {idx}"
                )


DenseEmbedder = QwenEmbeddings