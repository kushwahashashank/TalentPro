from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from talent_pro.config import PipelineSettings, get_pipeline_settings
from talent_pro.embeddings import DenseEmbedderProtocol, SparseEmbedder, create_dense_embedder
from talent_pro.retrieval.aggregator import (
    AggregationConfig,
    CandidateMatch,
    aggregate_candidates,
)
from talent_pro.retrieval.filters import RetrievalFilters, build_milvus_filter
from talent_pro.vectorstore import ZillizResumeRepository, create_zilliz_client


@dataclass(frozen=True)
class RetrievalResult:
    query: str
    filter_expr: str | None
    rrf_k: int
    chunk_limit: int
    total_chunks_retrieved: int
    candidates: tuple[CandidateMatch, ...]


class HybridResumeRetriever:
    """Runs filtered dense + sparse Zilliz hybrid search and aggregates hits by candidate."""

    def __init__(
        self,
        *,
        settings: PipelineSettings | None = None,
        repository: ZillizResumeRepository | None = None,
        dense_embedder: DenseEmbedderProtocol | None = None,
        sparse_embedder: SparseEmbedder | None = None,
        aggregation_config: AggregationConfig | None = None,
        chunk_oversample: int = 6,
        min_chunk_limit: int = 20,
        max_chunk_limit: int = 200,
    ) -> None:
        if chunk_oversample < 1:
            raise ValueError("chunk_oversample must be >= 1.")
        if min_chunk_limit < 1 or max_chunk_limit < min_chunk_limit:
            raise ValueError("Require 1 <= min_chunk_limit <= max_chunk_limit.")

        self._settings = settings or get_pipeline_settings()
        self._owns_repository = repository is None
        if repository is None:
            client = create_zilliz_client(self._settings.zilliz)
            self._repository = ZillizResumeRepository(
                client,
                self._settings.zilliz.collection_name,
                enable_hybrid=self._settings.embeddings.enable_hybrid,
            )
        else:
            self._repository = repository

        self._dense = dense_embedder or create_dense_embedder(
            provider=self._settings.embeddings.provider,
            model_name=self._settings.embeddings.dense_model,
            dimension=self._settings.embeddings.dense_dimension,
            batch_size=self._settings.embeddings.batch_size,
        )
        self._sparse = sparse_embedder or SparseEmbedder()
        self._aggregation_config = aggregation_config or AggregationConfig()
        self._chunk_oversample = chunk_oversample
        self._min_chunk_limit = min_chunk_limit
        self._max_chunk_limit = max_chunk_limit

    def close(self) -> None:
        if self._owns_repository:
            self._repository.close()

    def __enter__(self) -> HybridResumeRetriever:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _resolve_chunk_limit(self, top_k: int, chunk_limit: int | None) -> int:
        if chunk_limit is not None:
            if chunk_limit < 1:
                raise ValueError("chunk_limit must be >= 1.")
            return chunk_limit
        scaled = max(top_k * self._chunk_oversample, self._min_chunk_limit)
        return min(scaled, self._max_chunk_limit)

    def search_chunks(
        self,
        query: str,
        *,
        filters: RetrievalFilters | None = None,
        extra_expr: str | None = None,
        limit: int = 20,
        rrf_k: int | None = None,
    ) -> tuple[list[dict[str, Any]], str | None]:
        cleaned_query = query.strip()
        if not cleaned_query:
            raise ValueError("query must not be empty.")
        if limit < 1:
            raise ValueError("limit must be >= 1.")

        active_filters = RetrievalFilters() if filters is None else filters
        filter_expr = build_milvus_filter(
            active_filters,
            extra_expr=extra_expr,
            expand_skill_aliases=True,
        )
        effective_rrf_k = self._settings.zilliz.rrf_k if rrf_k is None else rrf_k

        dense_vec = self._dense.embed_query(cleaned_query)
        sparse_vec = (
            self._sparse.embed_query(cleaned_query)
            if self._repository.enable_hybrid
            else None
        )

        # Match this keyword argument (filter_expr / expr / filter) to repository.py from Step 1.
        hits = self._repository.hybrid_search(
            dense_vec,
            sparse_vec,
            limit=limit,
            prefetch_limit=max(limit, 60),
            rrf_k=effective_rrf_k,
            filter_expr=filter_expr,
        )
        return hits, filter_expr

    def search_candidates(
        self,
        query: str,
        *,
        top_k: int = 5,
        filters: RetrievalFilters | None = None,
        extra_expr: str | None = None,
        chunk_limit: int | None = None,
        rrf_k: int | None = None,
        aggregation_config: AggregationConfig | None = None,
    ) -> RetrievalResult:
        if top_k < 1:
            raise ValueError("top_k must be >= 1.")

        fetch_limit = self._resolve_chunk_limit(top_k, chunk_limit)
        effective_rrf_k = self._settings.zilliz.rrf_k if rrf_k is None else rrf_k
        hits, filter_expr = self.search_chunks(
            query,
            filters=filters,
            extra_expr=extra_expr,
            limit=fetch_limit,
            rrf_k=effective_rrf_k,
        )
        candidates = aggregate_candidates(
            hits,
            config=aggregation_config or self._aggregation_config,
            limit=top_k,
        )
        return RetrievalResult(
            query=query.strip(),
            filter_expr=filter_expr,
            rrf_k=effective_rrf_k,
            chunk_limit=fetch_limit,
            total_chunks_retrieved=len(hits),
            candidates=tuple(candidates),
        )