from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from pymilvus import AnnSearchRequest, MilvusClient, RRFRanker

from talent_pro.vectorstore.collections import (
    DENSE_VECTOR_NAME,
    FIELD_MAX_BYTES,
    SKILLS_MAX_CAPACITY,
    SPARSE_VECTOR_NAME,
)

SEARCH_OUTPUT_FIELDS: list[str] = [
    "candidate_id",
    "candidate_id_basis",
    "source_file",
    "file_hash",
    "content_hash",
    "candidate_name",
    "email",
    "phone",
    "location",
    "location_display",
    "seniority_level",
    "years_experience",
    "has_years_experience",
    "skills",
    "skills_display_json",
    "extraction_source",
    "chunk_id",
    "chunk_index",
    "section_type",
    "start_char",
    "end_char",
    "char_len",
    "text",
    "embedding_text",
]


@dataclass(frozen=True)
class ChunkRecord:
    chunk_id: str
    embedding_text: str
    payload: dict[str, Any]


def _truncate_utf8(value: Any, max_bytes: int) -> str:
    text = "" if value is None else str(value)
    encoded = text.encode("utf-8")
    if len(encoded) <= max_bytes:
        return text
    return encoded[:max_bytes].decode("utf-8", errors="ignore")


def _dump_json_list_within_bytes(items: Sequence[str], max_bytes: int) -> str:
    kept: list[str] = []
    for item in items:
        candidate = json.dumps([*kept, str(item)], ensure_ascii=False)
        if len(candidate.encode("utf-8")) > max_bytes:
            break
        kept.append(str(item))
    return json.dumps(kept, ensure_ascii=False)


def _escape_expr_str(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"')


def _format_hit(hit: Any) -> dict[str, Any]:
    if isinstance(hit, dict):
        entity = dict(hit.get("entity") or {})
        score = hit.get("distance", hit.get("score"))
        point_id = hit.get("id")
    else:
        entity = dict(getattr(hit, "entity", None) or {})
        score = getattr(hit, "distance", getattr(hit, "score", None))
        point_id = getattr(hit, "id", None)
    return {
        "id": str(point_id) if point_id is not None else entity.get("chunk_id"),
        "score": float(score) if score is not None else 0.0,
        "payload": entity,
    }


class ZillizResumeRepository:
    """High-level Zilliz/Milvus repository for talent-pro resume chunks."""

    def __init__(
        self,
        client: MilvusClient,
        collection_name: str,
        *,
        enable_hybrid: bool = True,
    ) -> None:
        self._client = client
        self._collection_name = collection_name
        self._enable_hybrid = enable_hybrid

    @property
    def collection_name(self) -> str:
        return self._collection_name

    @property
    def enable_hybrid(self) -> bool:
        return self._enable_hybrid

    def delete_candidate(self, candidate_id: str) -> None:
        """Delete all stored chunks for candidate_id to avoid orphan chunks on re-ingest."""
        expr = f'candidate_id == "{_escape_expr_str(candidate_id)}"'
        self._client.delete(collection_name=self._collection_name, filter=expr)

    def delete_source_file(self, source_file: str) -> None:
        """Delete stale chunks previously ingested from the same filename under an older candidate_id."""
        expr = f'source_file == "{_escape_expr_str(source_file)}"'
        self._client.delete(collection_name=self._collection_name, filter=expr)
        
    def upsert_chunks(
        self,
        records: Sequence[ChunkRecord],
        dense_vectors: Sequence[Sequence[float]],
        sparse_vectors: Sequence[dict[int, float]] | None = None,
        *,
        batch_size: int = 64,
    ) -> int:
        if len(records) != len(dense_vectors):
            raise ValueError(f"Length mismatch: records={len(records)}, dense={len(dense_vectors)}")
        if self._enable_hybrid:
            if sparse_vectors is None or len(sparse_vectors) != len(records):
                actual = 0 if sparse_vectors is None else len(sparse_vectors)
                raise ValueError(f"Hybrid mode requires sparse vectors matching records ({len(records)}), got {actual}")
        if not records:
            return 0

        rows: list[dict[str, Any]] = []
        for idx, (rec, d_vec) in enumerate(zip(records, dense_vectors, strict=True)):
            p = rec.payload
            raw_id = str(rec.chunk_id).strip()
            point_id = (
                raw_id
                if 0 < len(raw_id.encode("utf-8")) <= FIELD_MAX_BYTES["id"]
                else hashlib.sha256(raw_id.encode("utf-8")).hexdigest()
            )

            years_raw = p.get("years_experience")
            has_years = years_raw is not None
            years_val = float(years_raw) if has_years else -1.0

            skills_norm = [
                _truncate_utf8(s, FIELD_MAX_BYTES["skills_item"])
                for s in (p.get("skills") or [])[:SKILLS_MAX_CAPACITY]
            ]
            skills_display = p.get("skills_display") or skills_norm

            row: dict[str, Any] = {
                "id": point_id,
                DENSE_VECTOR_NAME: [float(x) for x in d_vec],
                "candidate_id": _truncate_utf8(p.get("candidate_id"), FIELD_MAX_BYTES["candidate_id"]),
                "candidate_id_basis": _truncate_utf8(p.get("candidate_id_basis"), FIELD_MAX_BYTES["candidate_id_basis"]),
                "source_file": _truncate_utf8(p.get("source_file"), FIELD_MAX_BYTES["source_file"]),
                "file_hash": _truncate_utf8(p.get("file_hash"), FIELD_MAX_BYTES["file_hash"]),
                "content_hash": _truncate_utf8(p.get("content_hash"), FIELD_MAX_BYTES["content_hash"]),
                "candidate_name": _truncate_utf8(p.get("candidate_name"), FIELD_MAX_BYTES["candidate_name"]),
                "email": _truncate_utf8(p.get("email"), FIELD_MAX_BYTES["email"]),
                "phone": _truncate_utf8(p.get("phone"), FIELD_MAX_BYTES["phone"]),
                "location": _truncate_utf8(p.get("location"), FIELD_MAX_BYTES["location"]),
                "location_display": _truncate_utf8(p.get("location_display"), FIELD_MAX_BYTES["location_display"]),
                "seniority_level": _truncate_utf8(p.get("seniority_level") or "unknown", FIELD_MAX_BYTES["seniority_level"]),
                "years_experience": years_val,
                "has_years_experience": has_years,
                "skills": skills_norm,
                "skills_display_json": _dump_json_list_within_bytes(
                    skills_display, FIELD_MAX_BYTES["skills_display_json"]
                ),
                "extraction_source": _truncate_utf8(p.get("extraction_source"), FIELD_MAX_BYTES["extraction_source"]),
                "chunk_id": _truncate_utf8(rec.chunk_id, FIELD_MAX_BYTES["chunk_id"]),
                "chunk_index": int(p.get("chunk_index", idx)),
                "section_type": _truncate_utf8(p.get("section_type"), FIELD_MAX_BYTES["section_type"]),
                "start_char": int(p.get("start_char", 0)),
                "end_char": int(p.get("end_char", 0)),
                "char_len": int(p.get("char_len", len(str(p.get("text", ""))))),
                "text": _truncate_utf8(p.get("text"), FIELD_MAX_BYTES["text"]),
                "embedding_text": _truncate_utf8(rec.embedding_text, FIELD_MAX_BYTES["embedding_text"]),
            }
            if self._enable_hybrid and sparse_vectors is not None:
                row[SPARSE_VECTOR_NAME] = sparse_vectors[idx]

            rows.append(row)

        for start in range(0, len(rows), batch_size):
            self._client.upsert(
                collection_name=self._collection_name,
                data=rows[start : start + batch_size],
            )
        return len(rows)

    def _find_one_by_field(self, field: str, value: str) -> dict[str, Any] | None:
            expr = f'{field} == "{_escape_expr_str(value)}"'
            results = self._client.query(
                collection_name=self._collection_name,
                filter=expr,
                output_fields=["candidate_id", "candidate_id_basis", "source_file", "file_hash", "content_hash"],
                limit=1,
                consistency_level="Strong",
            )
            return dict(results[0]) if results else None

    def find_by_content_hash(self, content_hash: str) -> dict[str, Any] | None:
        return self._find_one_by_field("content_hash", content_hash)

    def find_by_candidate_id(self, candidate_id: str) -> dict[str, Any] | None:
        return self._find_one_by_field("candidate_id", candidate_id)

    def search_dense(
        self,
        dense_vector: Sequence[float],
        *,
        limit: int = 20,
        filter_expr: str | None = None,
    ) -> list[dict[str, Any]]:
        kwargs: dict[str, Any] = {
            "collection_name": self._collection_name,
            "data": [list(dense_vector)],
            "anns_field": DENSE_VECTOR_NAME,
            "limit": limit,
            "search_params": {"metric_type": "COSINE", "params": {}},
            "output_fields": SEARCH_OUTPUT_FIELDS,
        }
        if filter_expr:
            kwargs["filter"] = filter_expr

        results = self._client.search(**kwargs)
        hits = results[0] if results else []
        return [_format_hit(hit) for hit in hits]

    def hybrid_search(
        self,
        dense_vector: Sequence[float],
        sparse_vector: dict[int, float] | None = None,
        *,
        limit: int = 20,
        prefetch_limit: int = 60,
        filter_expr: str | None = None,
        rrf_k: int = 60,
    ) -> list[dict[str, Any]]:
        """Run dense + sparse hybrid search fused via RRF; falls back to dense-only if disabled/empty."""
        if not self._enable_hybrid or not sparse_vector:
            return self.search_dense(dense_vector, limit=limit, filter_expr=filter_expr)

        dense_req = AnnSearchRequest(
            data=[list(dense_vector)],
            anns_field=DENSE_VECTOR_NAME,
            param={"metric_type": "COSINE", "params": {}},
            limit=prefetch_limit,
            expr=filter_expr or "",
        )
        sparse_req = AnnSearchRequest(
            data=[sparse_vector],
            anns_field=SPARSE_VECTOR_NAME,
            param={"metric_type": "IP", "params": {}},
            limit=prefetch_limit,
            expr=filter_expr or "",
        )
        results = self._client.hybrid_search(
            collection_name=self._collection_name,
            reqs=[dense_req, sparse_req],
            ranker=RRFRanker(k=rrf_k),
            limit=limit,
            output_fields=SEARCH_OUTPUT_FIELDS,
        )
        hits = results[0] if results else []
        return [_format_hit(hit) for hit in hits]

    def count_points(self) -> int:
        try:
            res = self._client.query(
                collection_name=self._collection_name,
                filter="",
                output_fields=["count(*)"],
                consistency_level="Strong",
            )
            if res and "count(*)" in res[0]:
                return int(res[0]["count(*)"])
        except Exception:
            pass
        stats = self._client.get_collection_stats(self._collection_name)
        return int(stats.get("row_count", 0))

    def list_candidate_summaries(
        self,
        *,
        page_size: int = 500,
        max_rows: int = 16_000,
    ) -> list[dict[str, Any]]:
        """Return one deduplicated metadata summary dict per candidate_id with chunk_count."""
        fields = [
            "candidate_id",
            "candidate_name",
            "source_file",
            "email",
            "location_display",
            "seniority_level",
            "years_experience",
            "has_years_experience",
            "skills",
            "skills_display_json",
            "extraction_source",
        ]
        grouped: dict[str, dict[str, Any]] = {}
        offset = 0

        while offset < max_rows:
            batch = self._client.query(
                collection_name=self._collection_name,
                filter='candidate_id != ""',
                output_fields=fields,
                limit=min(page_size, max_rows - offset),
                offset=offset,
                consistency_level="Strong",
            )
            if not batch:
                break

            for row in batch:
                cand_id = str(row.get("candidate_id") or "").strip()
                if not cand_id:
                    continue
                if cand_id not in grouped:
                    has_years = bool(row.get("has_years_experience"))
                    raw_years = row.get("years_experience")
                    years_val: float | None = None
                    if has_years and raw_years is not None:
                        try:
                            num = float(raw_years)
                            if num >= 0:
                                years_val = round(num, 2)
                        except (TypeError, ValueError):
                            years_val = None

                    skills = [str(s) for s in (row.get("skills") or [])]
                    skills_display = list(skills)
                    raw_json = row.get("skills_display_json")
                    if isinstance(raw_json, str) and raw_json.strip():
                        try:
                            parsed = json.loads(raw_json)
                            if isinstance(parsed, list) and parsed:
                                skills_display = [str(s) for s in parsed]
                        except json.JSONDecodeError:
                            pass

                    grouped[cand_id] = {
                        "candidate_id": cand_id,
                        "candidate_name": row.get("candidate_name") or None,
                        "source_file": row.get("source_file") or None,
                        "email": row.get("email") or None,
                        "location_display": row.get("location_display") or None,
                        "seniority_level": str(row.get("seniority_level") or "unknown").lower(),
                        "years_experience": years_val,
                        "has_years_experience": years_val is not None,
                        "skills": skills,
                        "skills_display": skills_display,
                        "extraction_source": row.get("extraction_source") or None,
                        "chunk_count": 0,
                    }
                grouped[cand_id]["chunk_count"] += 1

            offset += len(batch)
            if len(batch) < page_size:
                break

        summaries = list(grouped.values())
        summaries.sort(key=lambda r: (r["candidate_name"] or r["source_file"] or r["candidate_id"]).lower())
        return summaries

    def get_candidate_resume_fallback(self, candidate_id: str) -> dict[str, Any] | None:
        """Reconstruct resume text from indexed chunks when original file storage is unavailable."""
        rows = self._client.query(
            collection_name=self._collection_name,
            filter=f'candidate_id == "{_escape_expr_str(candidate_id)}"',
            output_fields=[
                "candidate_id",
                "candidate_name",
                "source_file",
                "chunk_index",
                "section_type",
                "text",
            ],
            limit=200,
        )
        if not rows:
            return None

        ordered = sorted(rows, key=lambda r: int(r.get("chunk_index", 0) or 0))
        parts: list[str] = []
        seen: set[str] = set()
        for row in ordered:
            chunk_text = str(row.get("text") or "").strip()
            if chunk_text and chunk_text not in seen:
                seen.add(chunk_text)
                parts.append(chunk_text)

        if not parts:
            return None

        first = ordered[0]
        return {
            "candidate_id": str(first.get("candidate_id") or candidate_id),
            "candidate_name": first.get("candidate_name") or None,
            "source_file": first.get("source_file") or None,
            "text": "\n\n".join(parts),
        }

    def close(self) -> None:
        self._client.close()