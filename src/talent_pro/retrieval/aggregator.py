from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Literal, Mapping, Sequence

AggregationStrategy = Literal["max_plus_bonus", "max", "mean_top_k"]


@dataclass(frozen=True)
class AggregationConfig:
    strategy: AggregationStrategy = "max_plus_bonus"
    secondary_weight: float = 0.25
    max_secondary_chunks: int = 2
    top_k_chunks: int = 3
    max_chunks_per_candidate: int = 3
    section_weights: Mapping[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.secondary_weight < 0:
            raise ValueError("secondary_weight must be >= 0.")
        if self.max_secondary_chunks < 0:
            raise ValueError("max_secondary_chunks must be >= 0.")
        if self.top_k_chunks < 1:
            raise ValueError("top_k_chunks must be >= 1.")
        if self.max_chunks_per_candidate < 1:
            raise ValueError("max_chunks_per_candidate must be >= 1.")


@dataclass(frozen=True)
class ChunkMatch:
    chunk_id: str
    chunk_index: int
    section_type: str
    raw_score: float
    weighted_score: float
    text: str
    char_len: int


@dataclass(frozen=True)
class CandidateMatch:
    candidate_id: str
    score: float
    best_chunk_score: float
    candidate_name: str | None
    source_file: str | None
    email: str | None
    location: str | None
    location_display: str | None
    seniority_level: str
    years_experience: float | None
    has_years_experience: bool
    skills: tuple[str, ...]
    skills_display: tuple[str, ...]
    extraction_source: str | None
    matched_sections: tuple[str, ...]
    matched_chunks: tuple[ChunkMatch, ...]
    total_matched_chunks: int


def _extract_years(payload: Mapping[str, Any]) -> tuple[float | None, bool]:
    has_flag = payload.get("has_years_experience")
    raw_years = payload.get("years_experience")
    if has_flag is False or raw_years is None:
        return None, False
    try:
        years = float(raw_years)
    except (TypeError, ValueError):
        return None, False
    if years < 0:
        return None, False
    return round(years, 2), True


def _opt_str(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None

def _extract_skills_display(
    payload: Mapping[str, Any],
    fallback: tuple[str, ...],
) -> tuple[str, ...]:
    raw_list = payload.get("skills_display")
    if isinstance(raw_list, (list, tuple)) and raw_list:
        cleaned = tuple(str(s).strip() for s in raw_list if s is not None and str(s).strip())
        if cleaned:
            return cleaned

    raw_json = payload.get("skills_display_json")
    if isinstance(raw_json, str) and raw_json.strip():
        try:
            parsed = json.loads(raw_json)
        except json.JSONDecodeError:
            return fallback
        if isinstance(parsed, list) and parsed:
            cleaned = tuple(str(s).strip() for s in parsed if s is not None and str(s).strip())
            if cleaned:
                return cleaned

    return fallback

def _compute_score(scores: Sequence[float], cfg: AggregationConfig) -> float:
    if not scores:
        return 0.0
    if cfg.strategy == "max":
        return scores[0]
    if cfg.strategy == "mean_top_k":
        top = scores[: cfg.top_k_chunks]
        return sum(top) / len(top)
    if cfg.strategy == "max_plus_bonus":
        bonus_slice = scores[1 : 1 + cfg.max_secondary_chunks]
        return scores[0] + cfg.secondary_weight * sum(bonus_slice)
    raise ValueError(f"Unsupported aggregation strategy: {cfg.strategy!r}")


def aggregate_candidates(
    hits: Sequence[Mapping[str, Any]],
    *,
    config: AggregationConfig | None = None,
    limit: int | None = None,
) -> list[CandidateMatch]:
    """Group chunk-level hybrid search hits into ranked candidate-level matches."""
    if not hits or (limit is not None and limit <= 0):
        return []

    cfg = config or AggregationConfig()
    by_candidate: dict[str, dict[str, tuple[ChunkMatch, Mapping[str, Any]]]] = {}

    for idx, hit in enumerate(hits):
        payload = hit.get("payload") or {}
        if not isinstance(payload, Mapping):
            continue

        cand_id = str(payload.get("candidate_id") or payload.get("source_file") or hit.get("id") or "").strip()
        if not cand_id:
            continue

        chunk_id = str(payload.get("chunk_id") or hit.get("id") or f"{cand_id}:{idx}")
        section_type = str(payload.get("section_type") or "other").strip().lower()
        raw_score = float(hit.get("score") or 0.0)
        weight = float(cfg.section_weights.get(section_type, 1.0))
        weighted_score = raw_score * weight
        text = str(payload.get("text") or "")

        match = ChunkMatch(
            chunk_id=chunk_id,
            chunk_index=int(payload.get("chunk_index", 0) or 0),
            section_type=section_type,
            raw_score=raw_score,
            weighted_score=weighted_score,
            text=text,
            char_len=int(payload.get("char_len", len(text)) or len(text)),
        )

        cand_chunks = by_candidate.setdefault(cand_id, {})
        existing = cand_chunks.get(chunk_id)
        if existing is None or match.weighted_score > existing[0].weighted_score:
            cand_chunks[chunk_id] = (match, payload)

    results: list[CandidateMatch] = []
    for cand_id, chunk_map in by_candidate.items():
        sorted_pairs = sorted(
            chunk_map.values(),
            key=lambda pair: (-pair[0].weighted_score, -pair[0].raw_score, pair[0].chunk_index, pair[0].chunk_id),
        )
        chunks = [p[0] for p in sorted_pairs]
        top_payload = sorted_pairs[0][1]

        weighted_scores = [c.weighted_score for c in chunks]
        score = _compute_score(weighted_scores, cfg)
        years, has_years = _extract_years(top_payload)

        matched_sections: list[str] = []
        seen_secs: set[str] = set()
        for c in chunks:
            if c.section_type not in seen_secs:
                seen_secs.add(c.section_type)
                matched_sections.append(c.section_type)

        skills = tuple(str(s) for s in (top_payload.get("skills") or []))
        skills_display = _extract_skills_display(top_payload, skills)

        results.append(
            CandidateMatch(
                candidate_id=cand_id,
                score=score,
                best_chunk_score=chunks[0].weighted_score,
                candidate_name=_opt_str(top_payload.get("candidate_name")),
                source_file=_opt_str(top_payload.get("source_file")),
                email=_opt_str(top_payload.get("email")),
                location=_opt_str(top_payload.get("location")),
                location_display=_opt_str(top_payload.get("location_display")),
                seniority_level=str(top_payload.get("seniority_level") or "unknown").strip().lower(),
                years_experience=years,
                has_years_experience=has_years,
                skills=skills,
                skills_display=skills_display,
                extraction_source=_opt_str(top_payload.get("extraction_source")),
                matched_sections=tuple(matched_sections),
                matched_chunks=tuple(chunks[: cfg.max_chunks_per_candidate]),
                total_matched_chunks=len(chunks),
            )
        )

    results.sort(key=lambda c: (-c.score, -c.best_chunk_score, c.candidate_id))
    return results[:limit] if limit is not None else results