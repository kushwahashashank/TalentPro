from __future__ import annotations

import logging
from typing import Any

from pymilvus import DataType, MilvusClient

logger = logging.getLogger(__name__)

DENSE_VECTOR_NAME = "dense_vector"
SPARSE_VECTOR_NAME = "sparse_vector"

FIELD_MAX_BYTES: dict[str, int] = {
    "id": 64,
    "candidate_id": 64,
    "candidate_id_basis": 32,
    "source_file": 512,
    "file_hash": 64,
    "content_hash": 64,
    "candidate_name": 256,
    "email": 256,
    "phone": 64,
    "location": 256,
    "location_display": 256,
    "seniority_level": 64,
    "skills_item": 128,
    "skills_display_json": 4096,
    "extraction_source": 64,
    "chunk_id": 64,
    "section_type": 64,
    "text": 16384,
    "embedding_text": 16384,
}
SKILLS_MAX_CAPACITY = 200

REQUIRED_SCALAR_FIELDS: tuple[str, ...] = (
    "id",
    "candidate_id",
    "source_file",
    "file_hash",
    "content_hash",
    "seniority_level",
    "years_experience",
    "has_years_experience",
    "location",
    "skills",
    "section_type",
    "extraction_source",
    "text",
    "embedding_text",
)


def _field_attr(field: Any, key: str, default: Any = None) -> Any:
    if isinstance(field, dict):
        return field.get(key, default)
    return getattr(field, key, default)


def _build_schema(client: MilvusClient, *, dense_dimension: int, enable_hybrid: bool) -> Any:
    schema = client.create_schema(
        auto_id=False,
        enable_dynamic_field=False,
    )

    schema.add_field("id", datatype=DataType.VARCHAR, is_primary=True, max_length=FIELD_MAX_BYTES["id"])
    schema.add_field(DENSE_VECTOR_NAME, datatype=DataType.FLOAT_VECTOR, dim=dense_dimension)
    if enable_hybrid:
        schema.add_field(SPARSE_VECTOR_NAME, datatype=DataType.SPARSE_FLOAT_VECTOR)

    schema.add_field("candidate_id", datatype=DataType.VARCHAR, max_length=FIELD_MAX_BYTES["candidate_id"])
    schema.add_field("candidate_id_basis", datatype=DataType.VARCHAR, max_length=FIELD_MAX_BYTES["candidate_id_basis"])
    schema.add_field("source_file", datatype=DataType.VARCHAR, max_length=FIELD_MAX_BYTES["source_file"])
    schema.add_field("file_hash", datatype=DataType.VARCHAR, max_length=FIELD_MAX_BYTES["file_hash"])
    schema.add_field("content_hash", datatype=DataType.VARCHAR, max_length=FIELD_MAX_BYTES["content_hash"])
    schema.add_field("candidate_name", datatype=DataType.VARCHAR, max_length=FIELD_MAX_BYTES["candidate_name"])
    schema.add_field("email", datatype=DataType.VARCHAR, max_length=FIELD_MAX_BYTES["email"])
    schema.add_field("phone", datatype=DataType.VARCHAR, max_length=FIELD_MAX_BYTES["phone"])
    schema.add_field("location", datatype=DataType.VARCHAR, max_length=FIELD_MAX_BYTES["location"])
    schema.add_field("location_display", datatype=DataType.VARCHAR, max_length=FIELD_MAX_BYTES["location_display"])
    schema.add_field("seniority_level", datatype=DataType.VARCHAR, max_length=FIELD_MAX_BYTES["seniority_level"])
    schema.add_field("years_experience", datatype=DataType.FLOAT)
    schema.add_field("has_years_experience", datatype=DataType.BOOL)
    schema.add_field(
        "skills",
        datatype=DataType.ARRAY,
        element_type=DataType.VARCHAR,
        max_capacity=SKILLS_MAX_CAPACITY,
        max_length=FIELD_MAX_BYTES["skills_item"],
    )
    schema.add_field("skills_display_json", datatype=DataType.VARCHAR, max_length=FIELD_MAX_BYTES["skills_display_json"])
    schema.add_field("extraction_source", datatype=DataType.VARCHAR, max_length=FIELD_MAX_BYTES["extraction_source"])
    schema.add_field("chunk_id", datatype=DataType.VARCHAR, max_length=FIELD_MAX_BYTES["chunk_id"])
    schema.add_field("chunk_index", datatype=DataType.INT64)
    schema.add_field("section_type", datatype=DataType.VARCHAR, max_length=FIELD_MAX_BYTES["section_type"])
    schema.add_field("start_char", datatype=DataType.INT64)
    schema.add_field("end_char", datatype=DataType.INT64)
    schema.add_field("char_len", datatype=DataType.INT64)
    schema.add_field("text", datatype=DataType.VARCHAR, max_length=FIELD_MAX_BYTES["text"])
    schema.add_field("embedding_text", datatype=DataType.VARCHAR, max_length=FIELD_MAX_BYTES["embedding_text"])
    return schema


def _build_index_params(client: MilvusClient, *, enable_hybrid: bool) -> Any:
    index_params = client.prepare_index_params()
    index_params.add_index(
        field_name=DENSE_VECTOR_NAME,
        index_type="AUTOINDEX",
        metric_type="COSINE",
    )
    if enable_hybrid:
        index_params.add_index(
            field_name=SPARSE_VECTOR_NAME,
            index_type="SPARSE_INVERTED_INDEX",
            metric_type="IP",
        )
    return index_params


def verify_collection(
    client: MilvusClient,
    *,
    collection_name: str,
    dense_dimension: int,
    enable_hybrid: bool = True,
) -> list[str]:
    """Return a list of schema mismatches; empty list means the collection is healthy."""
    if not client.has_collection(collection_name):
        return [f"Collection '{collection_name}' does not exist."]

    desc = client.describe_collection(collection_name)
    raw_fields = desc.get("fields", []) if isinstance(desc, dict) else getattr(desc, "fields", [])
    by_name = {str(_field_attr(f, "name")): f for f in raw_fields}

    issues: list[str] = []
    if DENSE_VECTOR_NAME not in by_name:
        issues.append(f"Missing dense vector field '{DENSE_VECTOR_NAME}'.")
    else:
        params = _field_attr(by_name[DENSE_VECTOR_NAME], "params", {}) or {}
        actual_dim = params.get("dim")
        if actual_dim is not None and int(actual_dim) != dense_dimension:
            issues.append(
                f"Dense vector '{DENSE_VECTOR_NAME}' dimension mismatch: "
                f"expected {dense_dimension}, found {actual_dim}."
            )

    if enable_hybrid and SPARSE_VECTOR_NAME not in by_name:
        issues.append(f"Missing sparse vector field '{SPARSE_VECTOR_NAME}' (enable_hybrid=True).")

    missing_scalars = [name for name in REQUIRED_SCALAR_FIELDS if name not in by_name]
    if missing_scalars:
        issues.append(f"Missing required scalar fields: {', '.join(missing_scalars)}.")

    return issues


def ensure_collection(
    client: MilvusClient,
    *,
    collection_name: str,
    dense_dimension: int,
    enable_hybrid: bool = True,
    recreate: bool = False,
) -> dict[str, Any]:
    """Idempotently create/verify and load the Zilliz collection."""
    created = False
    if recreate and client.has_collection(collection_name):
        logger.warning("Dropping existing collection '%s' (--recreate).", collection_name)
        client.drop_collection(collection_name)

    if not client.has_collection(collection_name):
        schema = _build_schema(client, dense_dimension=dense_dimension, enable_hybrid=enable_hybrid)
        index_params = _build_index_params(client, enable_hybrid=enable_hybrid)
        client.create_collection(
            collection_name=collection_name,
            schema=schema,
            index_params=index_params,
        )
        created = True
        logger.info(
            "Created Zilliz collection '%s' (dense=%d/COSINE, hybrid=%s).",
            collection_name,
            dense_dimension,
            enable_hybrid,
        )
    else:
        issues = verify_collection(
            client,
            collection_name=collection_name,
            dense_dimension=dense_dimension,
            enable_hybrid=enable_hybrid,
        )
        if issues:
            joined = "; ".join(issues)
            raise ValueError(
                f"Existing collection '{collection_name}' is incompatible: {joined} "
                "Use a different ZILLIZ_COLLECTION_NAME or run setup_zilliz.py --recreate."
            )

    client.load_collection(collection_name)
    return {
        "collection_name": collection_name,
        "created": created,
        "dense_dimension": dense_dimension,
        "enable_hybrid": enable_hybrid,
    }