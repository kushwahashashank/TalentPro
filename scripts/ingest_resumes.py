from __future__ import annotations

import argparse
import logging
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

from talent_pro.config import get_pipeline_settings
from talent_pro.embeddings import SparseEmbedder, create_dense_embedder
from talent_pro.ingestion.pipeline import IngestionResult, ResumeIngestionPipeline
from talent_pro.vectorstore import ZillizResumeRepository, create_zilliz_client, ensure_collection

logger = logging.getLogger(__name__)


def _build_llm_chain(*, heuristic_only: bool) -> list[tuple[str, Any]] | None:
    if heuristic_only:
        return None

    chain: list[tuple[str, Any]] = []
    for label, mod_path, cls_name in (
        ("groq", "talent_pro.llm.groq_client", "GroqClient"),
        ("gemini", "talent_pro.llm.gemini_client", "GeminiClient"),
        ("ollama", "talent_pro.llm.ollama_client", "OllamaClient"),
    ):
        try:
            module = __import__(mod_path, fromlist=[cls_name])
            chain.append((label, getattr(module, cls_name)()))
        except Exception as exc:
            logger.warning("Skipping %s: %s", cls_name, exc)

    if not chain:
        logger.warning("No LLM clients initialized; falling back to heuristic_fallback.")
        return None
    return chain


def _print_summary(results: list[IngestionResult]) -> None:
    print("\n=== Ingestion Summary ===")
    print(f"{'File':<36} {'Status':<10} {'CandID':<14} {'Source':<20} {'Chunks':>6}")
    print("-" * 92)
    by_candidate: dict[str, list[IngestionResult]] = defaultdict(list)

    for r in results:
        cid = f"{r.candidate_id[:8]}({r.candidate_id_basis})" if r.candidate_id else "-"
        src = r.extraction_source or "-"
        print(f"{r.source_file[:35]:<36} {r.status:<10} {cid:<14} {src[:19]:<20} {r.chunk_count:>6}")
        if r.reason:
            print(f"    reason: {r.reason}")
        if r.error:
            print(f"    ERROR: {r.error}")
        for w in r.warnings:
            print(f"    warn: {w}")
        if r.dry_run_path:
            print(f"    wrote: {r.dry_run_path}")
        if r.candidate_id:
            by_candidate[r.candidate_id].append(r)

    collisions = {cid: items for cid, items in by_candidate.items() if len(items) > 1}
    if collisions:
        print("\n=== Shared candidate_id Notice ===")
        for cid, items in collisions.items():
            files = ", ".join(f"{i.source_file} (hash={str(i.content_hash)[:8]})" for i in items)
            print(f"  {cid[:8]} ({items[0].candidate_id_basis}): {files}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ingest resumes into Zilliz Cloud (or dump to data/processed/).")
    parser.add_argument("--input-dir", type=Path, default=None, help="Directory of raw resumes.")
    parser.add_argument("--file", type=Path, default=None, help="Ingest a single resume file.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Directory for --dry-run JSON outputs.")
    parser.add_argument("--force", action="store_true", help="Re-ingest even if content_hash already exists.")
    parser.add_argument("--dry-run", action="store_true", help="Parse, extract, and chunk to JSON; skip Zilliz & Qwen3.")
    parser.add_argument("--heuristic-only", action="store_true", help="Skip LLM clients and use heuristic extraction.")
    parser.add_argument("--no-hybrid", action="store_true", help="Index dense vectors only (skip sparse vectors).")
    parser.add_argument(
        "--delay",
        type=float,
        default=0.0,
        help="Optional pause in seconds between processed files to avoid LLM rate limits (e.g. 3.0).",
    )
    return parser.parse_args()


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")
    args = parse_args()
    settings = get_pipeline_settings()
    enable_hybrid = settings.embeddings.enable_hybrid and not args.no_hybrid

    dense_embedder = None
    sparse_embedder = SparseEmbedder()
    llm_chain = _build_llm_chain(heuristic_only=args.heuristic_only)

    client = None
    repository: ZillizResumeRepository | None = None
    try:
        if not args.dry_run:
            dense_embedder = create_dense_embedder(
                provider=settings.embeddings.provider,
                model_name=settings.embeddings.dense_model,
                dimension=settings.embeddings.dense_dimension,
                batch_size=settings.embeddings.batch_size,
            )
            client = create_zilliz_client(settings.zilliz)
            ensure_collection(
                client,
                collection_name=settings.zilliz.collection_name,
                dense_dimension=dense_embedder.dimension,
                enable_hybrid=enable_hybrid,
            )
            repository = ZillizResumeRepository(
                client,
                settings.zilliz.collection_name,
                enable_hybrid=enable_hybrid,
            )

        pipeline = ResumeIngestionPipeline(
            settings=settings,
            repository=repository,
            dense_embedder=dense_embedder,
            sparse_embedder=sparse_embedder,
            llm_client=llm_chain,
        )

        if args.file:
            results = [pipeline.ingest_file(args.file, force=args.force, dry_run=args.dry_run, output_dir=args.output_dir)]
        else:
            results = pipeline.ingest_directory(
                args.input_dir,
                force=args.force,
                dry_run=args.dry_run,
                output_dir=args.output_dir,
                delay_seconds=args.delay,
            )

        _print_summary(results)

        if repository is not None:
            print(f"\nTotal rows in '{repository.collection_name}': {repository.count_points()}")

        return 1 if any(r.status == "failed" for r in results) else 0
    finally:
        if client is not None:
            client.close()


if __name__ == "__main__":
    sys.exit(main())