"""Unit tests for centralized skill synonym dictionary and pipeline integration."""

from __future__ import annotations

import pytest

from talent_pro.embeddings.sparse import SparseEmbedder, _token_to_index
from talent_pro.ingestion.metadata_extractor import SKILL_ALIASES, extract_metadata
from talent_pro.rag import (
    JobMatcher,
    canonicalize_skill,
    parse_job_description,
    parse_job_description_heuristic,
)
from talent_pro.retrieval.aggregator import CandidateMatch, ChunkMatch
from talent_pro.retrieval.filters import RetrievalFilters, build_milvus_filter
from talent_pro.retrieval.hybrid_search import RetrievalResult
from talent_pro.skills import (
    SKILL_GROUPS,
    canonicalize_skill_display,
    extract_skills_from_text,
    get_skill_aliases,
)


def test_skill_groups_have_no_conflicting_aliases() -> None:
    seen: dict[str, str] = {}
    for canonical_display, aliases in SKILL_GROUPS.items():
        for raw in (canonical_display, *aliases):
            norm = " ".join(raw.strip().lower().split())
            if norm in seen:
                assert seen[norm] == canonical_display
            seen[norm] = canonical_display


@pytest.mark.parametrize(
    ("variant", "expected_lower", "expected_display"),
    [
        ("React", "react", "React"),
        ("reactJS", "react", "React"),
        ("react js", "react", "React"),
        ("React.js", "react", "React"),
        ("react-js", "react", "React"),
        ("react_js", "react", "React"),
        ("NodeJS", "node.js", "Node.js"),
        ("node js", "node.js", "Node.js"),
        ("Next JS", "next.js", "Next.js"),
        ("expressjs", "express", "Express"),
        ("express js", "express", "Express"),
        ("k8s", "kubernetes", "Kubernetes"),
        ("postgres", "postgresql", "PostgreSQL"),
        ("golang", "go", "Go"),
        ("sklearn", "scikit-learn", "scikit-learn"),
        ("C Sharp", "c#", "C#"),
        ("dotnet", ".net", ".NET"),
        ("cpp", "c++", "C++"),
        ("genai", "generative ai", "Generative AI"),
        ("tailwindcss", "tailwind css", "Tailwind CSS"),
        ("MUI", "material ui", "Material UI"),
        ("cicd", "ci/cd", "CI/CD"),
        ("RESTful APIs", "rest api", "REST API"),
        ("PowerBI", "power bi", "Power BI"),
        ("BackboneJS", "backbone.js", "Backbone.js"),
    ],
)
def test_canonicalize_skill_variants(
    variant: str, expected_lower: str, expected_display: str
) -> None:
    assert canonicalize_skill(variant) == expected_lower
    assert canonicalize_skill_display(variant) == expected_display


def test_dynamic_js_fallback_does_not_conflate_java_and_javascript() -> None:
    assert canonicalize_skill("java") == "java"
    assert canonicalize_skill("javascript") == "javascript"
    assert canonicalize_skill("js") == "javascript"


def test_jd_parser_react_variants_produce_identical_criteria() -> None:
    parsed_joined = parse_job_description_heuristic("reactJS developer")
    parsed_spaced = parse_job_description_heuristic("react js developer")
    parsed_dotted = parse_job_description_heuristic("React.js developer")

    assert parsed_joined.required_skills == ("react",)
    assert parsed_spaced.required_skills == ("react",)
    assert parsed_dotted.required_skills == ("react",)
    assert parsed_joined.required_skills_display == ("React",)
    assert parsed_spaced.required_skills_display == ("React",)


def test_jd_parser_llm_canonicalizes_and_dedupes_synonyms() -> None:
    class _FakeLLM:
        def generate_json(self, system_prompt: str, user_prompt: str) -> dict:
            return {
                "role_title": "Frontend Engineer",
                "required_skills": ["React JS", "ReactJS", "TailwindCSS", "TS"],
                "nice_to_have_skills": ["React.js", "NextJS"],
                "seniority_levels": [],
                "min_years_experience": None,
                "max_years_experience": None,
                "location": None,
                "remote_allowed": False,
                "search_query": "Frontend Engineer with React and TypeScript",
            }

    parsed = parse_job_description("Frontend role", llm_client=_FakeLLM())
    assert parsed.required_skills == ("react", "tailwind css", "typescript")
    assert parsed.required_skills_display == ("React", "Tailwind CSS", "TypeScript")
    # React.js was already in required_skills as React, so it must not repeat in nice_to_have
    assert parsed.nice_to_have_skills == ("next.js",)


def test_jd_parser_llm_backfills_skills_on_short_query_when_empty() -> None:
    class _EmptySkillsLLM:
        def generate_json(self, system_prompt: str, user_prompt: str) -> dict:
            return {
                "role_title": "React JS Developer",
                "required_skills": [],
                "nice_to_have_skills": [],
                "seniority_levels": [],
                "min_years_experience": None,
                "max_years_experience": None,
                "location": None,
                "remote_allowed": False,
                "search_query": "React JS Developer",
            }

    parsed = parse_job_description("react js developer", llm_client=_EmptySkillsLLM())
    assert parsed.parse_source == "llm"
    assert parsed.required_skills == ("react",)
    assert parsed.required_skills_display == ("React",)


def test_heuristic_extraction_avoids_english_false_positives() -> None:
    prose = (
        "Let us go to the next step and excel at the rest of the spring 2024 roadmap "
        "using C#/.NET, React JS, PostgreSQL, and C++."
    )
    extracted = extract_skills_from_text(prose)
    lowered = {s.lower() for s in extracted}
    assert {"c#", ".net", "react", "postgresql", "c++"} <= lowered
    assert "go" not in lowered
    assert "next.js" not in lowered
    assert "microsoft excel" not in lowered
    assert "rest api" not in lowered
    assert "spring boot" not in lowered
    assert "c" not in lowered


def test_metadata_extractor_shares_aliases_and_normalizes_react_js() -> None:
    assert "react js" in SKILL_ALIASES
    meta = extract_metadata(
        "Senior Frontend Engineer\nSkills: React JS, NodeJS, TailwindCSS, Postgres, K8s\n5 years of experience"
    )
    assert meta.skills == ["React", "Node.js", "Tailwind CSS", "PostgreSQL", "Kubernetes"]


def test_milvus_filter_expands_skill_aliases_only_when_enabled() -> None:
    flt = RetrievalFilters(required_skills=("react", "postgresql"))
    default_expr = build_milvus_filter(flt)
    assert default_expr == 'array_contains_all(skills, ["react", "postgresql"]) && section_type != "header"'

    expanded_expr = build_milvus_filter(flt, expand_skill_aliases=True)
    assert expanded_expr is not None
    assert "array_contains_any(skills," in expanded_expr
    assert '"react js"' in expanded_expr
    assert '"reactjs"' in expanded_expr
    assert '"react.js"' in expanded_expr
    assert '"postgres"' in expanded_expr


def test_sparse_embed_query_bridges_react_js_and_reactjs() -> None:
    sparse = SparseEmbedder()
    q_spaced = sparse.embed_query("react js developer")
    q_joined = sparse.embed_query("reactJS developer")

    for tok in ("react", "reactjs", "react.js"):
        idx = _token_to_index(tok)
        assert idx in q_spaced
        assert idx in q_joined

    # Expanding ReactJS must not leak bare "js" token into the query vector.
    assert _token_to_index("js") not in q_joined


def test_job_matcher_matches_candidate_with_unnormalized_react_js_skill() -> None:
    jd = parse_job_description_heuristic("react js developer")
    cand = CandidateMatch(
        candidate_id="c-react",
        score=0.05,
        best_chunk_score=0.05,
        candidate_name="Frontend Dev",
        source_file="frontend.pdf",
        email=None,
        location="bengaluru, india",
        location_display="Bengaluru, India",
        seniority_level="mid",
        years_experience=3.0,
        has_years_experience=True,
        skills=("react js", "typescript"),
        skills_display=("React JS", "TypeScript"),
        extraction_source="llm",
        matched_sections=("experience",),
        matched_chunks=(
            ChunkMatch(
                chunk_id="c-react:1",
                chunk_index=1,
                section_type="experience",
                raw_score=0.05,
                weighted_score=0.05,
                text="Built ReactJS web applications.",
                char_len=31,
            ),
        ),
        total_matched_chunks=1,
    )

    class _AliasAwareFakeRetriever:
        def search_candidates(self, query: str, *, top_k: int = 5, filters: RetrievalFilters | None = None) -> RetrievalResult:
            assert filters is not None
            assert filters.required_skills == ("react",)
            aliases = set(get_skill_aliases("react"))
            matched = (cand,) if any(s in aliases for s in cand.skills) else ()
            return RetrievalResult(
                query=query,
                filter_expr=build_milvus_filter(filters, expand_skill_aliases=True),
                rrf_k=60,
                chunk_limit=20,
                total_chunks_retrieved=len(matched),
                candidates=matched,
            )

    res = JobMatcher(_AliasAwareFakeRetriever()).match(jd, top_k=5)
    assert res.applied_stage == "strict"
    assert len(res.matches) == 1
    assert res.matches[0].matched_required == ("React",)
    assert res.matches[0].required_coverage == 1.0


def test_product_management_and_ui_ux_jd_canonicalization() -> None:
    jd_text = (
        "I want a candidate with experience in Product Management\n"
        "and skills: Mind Maps, KPI Trees, High-Level System Designs, UI,\n"
        "UX, Wireframes/Prototypes, and Funnel Analysis."
    )
    parsed = parse_job_description_heuristic(jd_text)
    req = set(parsed.required_skills)
    assert {
        "product management",
        "mind mapping",
        "kpi trees",
        "system design",
        "ui/ux",
        "wireframing",
        "prototyping",
        "funnel analysis",
    } <= req
    assert canonicalize_skill("UI") == "ui/ux"
    assert canonicalize_skill("UX") == "ui/ux"
    assert canonicalize_skill("High-Level System Designs") == "system design"
