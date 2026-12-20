from __future__ import annotations

import pytest

from talent_pro.retrieval.aggregator import AggregationConfig, aggregate_candidates


def _hit(
    cand_id: str,
    chunk_id: str,
    score: float,
    section: str = "experience",
    chunk_index: int = 0,
    years: float = -1.0,
    has_years: bool = False,
) -> dict:
    return {
        "id": chunk_id,
        "score": score,
        "payload": {
            "candidate_id": cand_id,
            "candidate_name": cand_id.upper(),
            "source_file": f"{cand_id}.pdf",
            "chunk_id": chunk_id,
            "chunk_index": chunk_index,
            "section_type": section,
            "years_experience": years,
            "has_years_experience": has_years,
            "seniority_level": "senior",
            "skills": ["python", "sql"],
            "skills_display": ["Python", "SQL"],
            "text": f"{cand_id} {section} chunk {chunk_id}",
            "char_len": 25,
        },
    }


def test_focused_candidate_beats_long_mediocre_resume() -> None:
    hits = [
        _hit("focused", "f1", 0.0320, years=4.0, has_years=True),
        *[_hit("long", f"l{i}", 0.0200, chunk_index=i) for i in range(5)],
    ]
    ranked = aggregate_candidates(hits)
    assert [c.candidate_id for c in ranked] == ["focused", "long"]
    assert ranked[0].score == pytest.approx(0.0320)
    assert ranked[0].years_experience == 4.0
    assert ranked[0].has_years_experience is True
    assert ranked[1].score == pytest.approx(0.0300)
    assert ranked[1].years_experience is None
    assert ranked[1].has_years_experience is False
    assert ranked[1].total_matched_chunks == 5
    assert len(ranked[1].matched_chunks) == 3


def test_deduplicates_duplicate_chunk_ids() -> None:
    hits = [
        _hit("a", "c1", 0.0150, section="skills"),
        _hit("a", "c1", 0.0300, section="skills"),
    ]
    ranked = aggregate_candidates(hits)
    assert ranked[0].total_matched_chunks == 1
    assert ranked[0].score == pytest.approx(0.0300)


def test_strategies_and_section_weights() -> None:
    hits = [
        _hit("a", "a1", 0.030, section="summary"),
        _hit("a", "a2", 0.020, section="experience"),
        _hit("a", "a3", 0.010, section="education"),
    ]
    assert aggregate_candidates(hits, config=AggregationConfig(strategy="max"))[0].score == pytest.approx(0.030)
    assert (
        aggregate_candidates(hits, config=AggregationConfig(strategy="mean_top_k", top_k_chunks=2))[0].score
        == pytest.approx(0.025)
    )

    weighted = aggregate_candidates(
        hits,
        config=AggregationConfig(strategy="max", section_weights={"experience": 1.6, "summary": 1.0}),
    )
    assert weighted[0].score == pytest.approx(0.032)
    assert weighted[0].matched_sections[0] == "experience"


def test_empty_and_limit() -> None:
    assert aggregate_candidates([]) == []
    hits = [_hit("a", "a1", 0.03), _hit("b", "b1", 0.02)]
    assert aggregate_candidates(hits, limit=0) == []
    assert [c.candidate_id for c in aggregate_candidates(hits, limit=1)] == ["a"]

def test_parses_skills_display_json_and_falls_back() -> None:
    hits = [
        {
            "id": "c1:0",
            "score": 0.9,
            "payload": {
                "candidate_id": "c1",
                "chunk_id": "c1:0",
                "chunk_index": 0,
                "section_type": "skills",
                "text": "Python, FastAPI, PostgreSQL",
                "skills": ["python", "fastapi", "postgresql"],
                "skills_display_json": '["Python", "FastAPI", "PostgreSQL"]',
            },
        },
        {
            "id": "c2:0",
            "score": 0.8,
            "payload": {
                "candidate_id": "c2",
                "chunk_id": "c2:0",
                "chunk_index": 0,
                "section_type": "skills",
                "text": "python, sql",
                "skills": ["python", "sql"],
                "skills_display_json": "{bad-json",
            },
        },
    ]
    results = aggregate_candidates(hits)
    assert results[0].skills_display == ("Python", "FastAPI", "PostgreSQL")
    assert results[1].skills_display == ("python", "sql")