from __future__ import annotations

import argparse
import logging
import sys

from talent_pro.config import get_pipeline_settings
from talent_pro.embeddings import create_dense_embedder
from talent_pro.vectorstore import create_zilliz_client, ensure_collection, verify_collection


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Initialize or verify Zilliz Cloud collection for talent-pro.")
    parser.add_argument("--verify-only", action="store_true", help="Check schema without modifying Zilliz.")
    parser.add_argument(
        "--recreate",
        action="store_true",
        help="Drop and recreate the collection (destructive; wipes existing vectors).",
    )
    parser.add_argument("--collection", type=str, default=None, help="Override configured collection name.")
    parser.add_argument("--no-hybrid", action="store_true", help="Create/verify dense-only schema (no sparse field).")
    return parser.parse_args()


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")
    args = parse_args()

    settings = get_pipeline_settings()
    collection_name = args.collection or settings.zilliz.collection_name
    enable_hybrid = settings.embeddings.enable_hybrid and not args.no_hybrid

    dense_embedder = create_dense_embedder(
        provider=settings.embeddings.provider,
        model_name=settings.embeddings.dense_model,
        dimension=settings.embeddings.dense_dimension,
        batch_size=settings.embeddings.batch_size,
    )
    dense_dim = dense_embedder.dimension

    client = create_zilliz_client(settings.zilliz)
    try:
        if args.verify_only:
            issues = verify_collection(
                client,
                collection_name=collection_name,
                dense_dimension=dense_dim,
                enable_hybrid=enable_hybrid,
            )
            if issues:
                print(f"FAILED verification for '{collection_name}':")
                for issue in issues:
                    print(f"  - {issue}")
                return 1
            print(f"OK: '{collection_name}' matches dense={dense_dim}, hybrid={enable_hybrid}.")
            return 0

        result = ensure_collection(
            client,
            collection_name=collection_name,
            dense_dimension=dense_dim,
            enable_hybrid=enable_hybrid,
            recreate=args.recreate,
        )
        action = "Created" if result["created"] else "Verified and loaded"
        print(
            f"{action} collection '{result['collection_name']}' "
            f"(dense dim={result['dense_dimension']}, hybrid={result['enable_hybrid']})."
        )
        return 0
    finally:
        client.close()


if __name__ == "__main__":
    sys.exit(main())