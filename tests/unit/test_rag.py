from __future__ import annotations

import pytest

from talent_pro.rag import (
    CandidateExplainer,
    JobMatcher,
    canonicalize_skill,
    location_filter_term,
    parse_job_description,
    parse_job_description_heuristic,
)
from talent_pro.retrieval.aggregator import CandidateMatch, ChunkMatch
from talent_pro.retrieval.filters import RetrievalFilters, build_milvus_filter
from talent_pro.retrieval.hybrid_search import RetrievalResult


def _candidate(cid: str, name: str, skills: tuple[str, ...], score: float, years: float | None = 3.0) -> CandidateMatch:
    return CandidateMatch(
        candidate_id=cid,
        score=score,
        best_chunk_score=score,
        candidate_name=name,
        source_file=f"{cid}.pdf",
        email=None,
        location="noida, india",
        location_display="Noida, India",
        seniority_level="mid",
        years_experience=years,
        has_years_experience=years is not None,
        skills=skills,
        skills_display=skills,
        extraction_source="llm",
        matched_sections=("experience", "skills"),
        matched_chunks=(
            ChunkMatch(
                chunk_id=f"{cid}:1",
                chunk_index=1,
                section_type="experience",
                raw_score=score,
                weighted_score=score,
                text=f"{name} built FastAPI and PostgreSQL pipelines in Python.",
                char_len=60,
            ),
        ),
        total_matched_chunks=1,
    )


class _FakeRetriever:
    def __init__(self, responses: dict[str, tuple[CandidateMatch, ...]]) -> None:
        self._responses = responses
        self.calls: list[RetrievalFilters | None] = []

    def search_candidates(self, query: str, *, top_k: int = 5, filters: RetrievalFilters | None = None) -> RetrievalResult:
        self.calls.append(filters)
        expr = build_milvus_filter(filters)
        cands = self._responses.get(expr or "", ())
        return RetrievalResult(
            query=query,
            filter_expr=expr,
            rrf_k=60,
            chunk_limit=30,
            total_chunks_retrieved=len(cands),
            candidates=cands[:top_k],
        )


def test_heuristic_jd_parser_splits_required_and_preferred() -> None:
    jd_text = """
    Senior Python Backend Engineer
    Location: Bengaluru, India (Hybrid)
    Requirements:
    - 3+ years of experience building APIs in Python, FastAPI, PostgreSQL, and C++
    Nice to have:
    - Docker and Kubernetes experience
    """
    parsed = parse_job_description_heuristic(jd_text)
    assert parsed.role_title == "Senior Python Backend Engineer"
    assert parsed.min_years_experience == 3.0
    assert parsed.seniority_levels == ("senior",)
    assert parsed.location == "bengaluru, india"
    assert "python" in parsed.required_skills
    assert "c++" in parsed.required_skills
    assert "postgresql" in parsed.required_skills
    assert "docker" in parsed.nice_to_have_skills
    assert "kubernetes" in parsed.nice_to_have_skills


def test_skill_canonicalization_avoids_false_positives() -> None:
    assert canonicalize_skill("Python 3") == "python"
    assert canonicalize_skill("postgres") == "postgresql"
    assert canonicalize_skill("java") != canonicalize_skill("javascript")
    assert location_filter_term("Bengaluru, India") == "bengaluru"


def test_parse_jd_falls_back_on_llm_error() -> None:
    class _BrokenLLM:
        def generate_json(self, system_prompt: str, user_prompt: str) -> dict:
            raise RuntimeError("429 rate limit")

    parsed = parse_job_description("Python Developer with 2+ years in FastAPI", llm_client=_BrokenLLM())
    assert parsed.parse_source == "heuristic_fallback"
    assert parsed.warnings
    assert "python" in parsed.required_skills


def test_matcher_relaxes_until_hits_found() -> None:
    jd = parse_job_description_heuristic(
        "Mid Python Backend Engineer\nLocation: Pune, India\nRequirements:\n- 2+ years Python, FastAPI"
    )
    relaxed_expr = build_milvus_filter(
        RetrievalFilters(required_skills=("python", "fastapi"), min_years_experience=2.0)
    )
    fake = _FakeRetriever(
        {
            relaxed_expr or "": (
                _candidate("c1", "Dev A", ("python 3", "fastapi", "postgresql"), 0.045, years=2.5),
            )
        }
    )
    result = JobMatcher(fake).match(jd, top_k=3)
    assert result.applied_stage == "relaxed_seniority"
    assert result.relaxed_fields == ("location", "seniority_levels")
    assert result.matches[0].matched_required == ("Python", "FastAPI")
    assert result.matches[0].meets_years_requirement is True


def test_explainer_strips_hallucinated_chunks_and_backfills() -> None:
    jd = parse_job_description_heuristic("Python Backend Engineer\nRequirements:\n- Python, FastAPI")
    fake = _FakeRetriever(
        {
            build_milvus_filter(RetrievalFilters(required_skills=("python", "fastapi"))) or "": (
                _candidate("c1", "Dev A", ("python", "fastapi"), 0.048),
                _candidate("c2", "Dev B", ("python", "fastapi"), 0.040),
            )
        }
    )
    match_res = JobMatcher(fake).match(jd, top_k=5)

    class _FakeRankerLLM:
        def generate_json(self, system_prompt: str, user_prompt: str) -> dict:
            return {
                "evaluations": [
                    {
                        "candidate_id": "c1",
                        "fit_score": 86,
                        "verdict": "strong_fit",
                        "summary": "Strong Python and FastAPI fit.",
                        "strengths": ["Direct FastAPI experience"],
                        "gaps": [],
                        "evidence": [
                            {"chunk_id": "c1:1", "section_type": "wrong_section", "quote": "built FastAPI", "relevance": "core match"},
                            {"chunk_id": "fake_id", "section_type": "experience", "quote": "invented", "relevance": "bogus"},
                        ],
                    },
                    {"candidate_id": "ghost_candidate", "fit_score": 99, "verdict": "strong_fit"},
                ]
            }



    report = CandidateExplainer(llm_client=_FakeRankerLLM()).explain(match_res)
    assert report.explanation_source == "llm"
    assert [e.candidate_id for e in report.evaluations] == ["c1", "c2"]
    assert len(report.evaluations[0].evidence) == 1
    assert report.evaluations[0].evidence[0].section_type == "experience"
    assert report.evaluations[1].explanation_source == "heuristic_fallback"

def test_explainer_caps_citations_per_chunk() -> None:
    jd = parse_job_description_heuristic("Python Backend Engineer\nRequirements:\n- Python, FastAPI")
    c1 = _candidate("c1", "Dev A", ("python", "fastapi"), 0.048)
    c1 = CandidateMatch(
        **{
            **c1.__dict__,
            "matched_chunks": (
                c1.matched_chunks[0],
                ChunkMatch(
                    chunk_id="c1:2",
                    chunk_index=2,
                    section_type="projects",
                    raw_score=0.042,
                    weighted_score=0.042,
                    text="Built a PostgreSQL validation pipeline with pytest.",
                    char_len=51,
                ),
            ),
        }
    )
    fake = _FakeRetriever(
        {build_milvus_filter(RetrievalFilters(required_skills=("python", "fastapi"))) or "": (c1,)}
    )
    match_res = JobMatcher(fake).match(jd, top_k=3)

    class _DupChunkLLM:
        def generate_json(self, system_prompt: str, user_prompt: str) -> dict:
            return {
                "evaluations": [
                    {
                        "candidate_id": "c1",
                        "fit_score": 88,
                        "verdict": "strong_fit",
                        "summary": "Good match.",
                        "strengths": ["FastAPI"],
                        "gaps": [],
                        "evidence": [
                            {"chunk_id": "c1:1", "section_type": "experience", "quote": "first quote", "relevance": "r1"},
                            {"chunk_id": "c1:1", "section_type": "experience", "quote": "second quote", "relevance": "r2"},
                            {"chunk_id": "c1:2", "section_type": "projects", "quote": "third quote", "relevance": "r3"},
                        ],
                    }
                ]
            }

    report = CandidateExplainer(llm_client=_DupChunkLLM()).explain(match_res)
    assert [cite.chunk_id for cite in report.evaluations[0].evidence] == ["c1:1", "c1:2"]


def test_heuristic_explainer_caps_score_when_jd_has_no_parsed_skills() -> None:
    jd = parse_job_description_heuristic("Looking for a generalist team contributor")
    assert jd.required_skills == ()
    fake = _FakeRetriever({"section_type != \"header\"": (_candidate("c1", "Dev A", ("python",), 0.03),)})
    match_res = JobMatcher(fake).match(jd, top_k=3)
    report = CandidateExplainer().explain(match_res)
    assert report.evaluations[0].fit_score <= 60
    assert report.evaluations[0].verdict != "strong_fit"
    assert any("No structured skills" in g for g in report.evaluations[0].gaps)


def test_explainer_llm_error_falls_back_without_exposing_raw_error() -> None:
    jd = parse_job_description_heuristic("Python Backend Engineer\nRequirements:\n- Python, FastAPI")
    fake = _FakeRetriever(
        {
            build_milvus_filter(RetrievalFilters(required_skills=("python", "fastapi"))) or "": (
                _candidate("c1", "Dev A", ("python", "fastapi"), 0.048),
            )
        }
    )
    match_res = JobMatcher(fake).match(jd, top_k=3)

    class _FailingExplainLLM:
        def generate_json(self, system_prompt: str, user_prompt: str) -> dict:
            raise RuntimeError("429 sensitive upstream error payload")

    report = CandidateExplainer(llm_client=_FailingExplainLLM()).explain(match_res)
    assert report.explanation_source == "heuristic_fallback"
    assert len(report.evaluations) == 1
    assert report.warnings == ("Falling back to heuristic evaluation due to LLM issues.",)
    assert "429" not in report.warnings[0]
    assert "sensitive" not in report.warnings[0]