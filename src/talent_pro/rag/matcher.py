from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Protocol, Sequence

from talent_pro.rag.jd_parser import ParsedJobDescription
from talent_pro.retrieval.aggregator import CandidateMatch
from talent_pro.retrieval.filters import RetrievalFilters
from talent_pro.retrieval.hybrid_search import RetrievalResult

_SKILL_ALIAS_MAP: dict[str, str] = {
    "python3": "python",
    "python 3": "python",
    "py3": "python",
    "postgres": "postgresql",
    "psql": "postgresql",
    "k8s": "kubernetes",
    "node": "node.js",
    "nodejs": "node.js",
    "node js": "node.js",
    "reactjs": "react",
    "react.js": "react",
    "nextjs": "next.js",
    "next js": "next.js",
    "expressjs": "express",
    "express.js": "express",
    "express js": "express",
    "rest api": "restful apis",
    "rest apis": "restful apis",
    "restful api": "restful apis",
    "restful": "restful apis",
    "golang": "go",
    "ci/cd pipelines": "ci/cd",
    "cicd": "ci/cd",
    "sklearn": "scikit-learn",
    "scikit learn": "scikit-learn",
    "js": "javascript",
    "ts": "typescript",
    "amazon web services": "aws",
    "google cloud platform": "gcp",
    "google cloud": "gcp",
}


class CandidateRetrieverProtocol(Protocol):
    def search_candidates(
        self,
        query: str,
        *,
        top_k: int = 5,
        filters: RetrievalFilters | None = None,
    ) -> RetrievalResult: ...


@dataclass(frozen=True)
class CandidateMatchRecord:
    candidate: CandidateMatch
    retrieval_score: float
    normalized_retrieval_score: float
    match_score: float
    required_coverage: float | None
    nice_to_have_coverage: float | None
    matched_required: tuple[str, ...]
    missing_required: tuple[str, ...]
    matched_nice_to_have: tuple[str, ...]
    missing_nice_to_have: tuple[str, ...]
    meets_years_requirement: bool | None
    years_gap: float | None
    relaxed_fields: tuple[str, ...]


@dataclass(frozen=True)
class MatchResult:
    jd: ParsedJobDescription
    applied_stage: str
    applied_filter_expr: str | None
    relaxed_fields: tuple[str, ...]
    total_chunks_retrieved: int
    matches: tuple[CandidateMatchRecord, ...]


def canonicalize_skill(skill: str) -> str:
    norm = re.sub(r"\s+", " ", skill.strip().lower())
    return _SKILL_ALIAS_MAP.get(norm, norm)


def location_filter_term(location: str | None) -> str | None:
    """Use the leading city/region segment for Milvus LIKE so 'Bengaluru, India' matches 'Bengaluru'."""
    if not location:
        return None
    primary = location.split(",", 1)[0].strip().lower()
    return primary or None


def _compute_skill_overlap(
    jd_skills: Sequence[str],
    jd_display: Sequence[str],
    candidate_skills: Sequence[str],
) -> tuple[tuple[str, ...], tuple[str, ...], float | None]:
    if not jd_skills:
        return (), (), None
    cand_canonical = {canonicalize_skill(s) for s in candidate_skills if str(s).strip()}
    matched: list[str] = []
    missing: list[str] = []
    for norm, disp in zip(jd_skills, jd_display):
        if canonicalize_skill(norm) in cand_canonical:
            matched.append(disp)
        else:
            missing.append(disp)
    coverage = len(matched) / len(jd_skills)
    return tuple(matched), tuple(missing), round(coverage, 4)


def _build_filter_ladder(jd: ParsedJobDescription) -> list[tuple[str, RetrievalFilters, tuple[str, ...]]]:
    loc_term = location_filter_term(jd.location) if not jd.remote_allowed else None
    base_req = jd.required_skills
    base_sen = jd.seniority_levels
    base_min_y = jd.min_years_experience
    base_max_y = jd.max_years_experience

    ladder: list[tuple[str, RetrievalFilters, tuple[str, ...]]] = []
    seen_filters: set[RetrievalFilters] = set()

    def add(name: str, flt: RetrievalFilters, relaxed: tuple[str, ...]) -> None:
        if flt in seen_filters:
            return
        seen_filters.add(flt)
        ladder.append((name, flt, relaxed))

    add(
        "strict",
        RetrievalFilters(
            required_skills=base_req,
            seniority_levels=base_sen,
            min_years_experience=base_min_y,
            max_years_experience=base_max_y,
            location=loc_term,
        ),
        (),
    )
    if loc_term is not None:
        add(
            "relaxed_location",
            RetrievalFilters(
                required_skills=base_req,
                seniority_levels=base_sen,
                min_years_experience=base_min_y,
                max_years_experience=base_max_y,
                location=None,
            ),
            ("location",),
        )
    if base_sen:
        add(
            "relaxed_seniority",
            RetrievalFilters(
                required_skills=base_req,
                seniority_levels=(),
                min_years_experience=base_min_y,
                max_years_experience=base_max_y,
                location=None,
            ),
            tuple(f for f in ("location" if loc_term else "", "seniority_levels") if f),
        )
    if base_min_y is not None or base_max_y is not None:
        add(
            "relaxed_years_include_unknown",
            RetrievalFilters(
                required_skills=base_req,
                seniority_levels=(),
                min_years_experience=base_min_y,
                max_years_experience=base_max_y,
                include_unknown_years=True,
                location=None,
            ),
            tuple(f for f in ("location" if loc_term else "", "seniority_levels" if base_sen else "", "unknown_years") if f),
        )
        add(
            "relaxed_years",
            RetrievalFilters(
                required_skills=base_req,
                seniority_levels=(),
                min_years_experience=None,
                max_years_experience=None,
                location=None,
            ),
            tuple(f for f in ("location" if loc_term else "", "seniority_levels" if base_sen else "", "years_experience") if f),
        )
    if len(base_req) > 1 or base_req:
        all_any = tuple(dict.fromkeys([*base_req, *jd.nice_to_have_skills]))
        add(
            "relaxed_skills_any",
            RetrievalFilters(any_skills=all_any),
            tuple(
                f
                for f in (
                    "location" if loc_term else "",
                    "seniority_levels" if base_sen else "",
                    "years_experience" if (base_min_y is not None or base_max_y is not None) else "",
                    "required_skills_all_to_any",
                )
                if f
            ),
        )

    add(
        "unfiltered_hybrid",
        RetrievalFilters(),
        tuple(
            f
            for f in (
                "location" if loc_term else "",
                "seniority_levels" if base_sen else "",
                "years_experience" if (base_min_y is not None or base_max_y is not None) else "",
                "required_skills" if base_req else "",
            )
            if f
        ),
    )
    return ladder


def _score_candidate(
    norm_retrieval: float,
    req_cov: float | None,
    nice_cov: float | None,
) -> float:
    if req_cov is not None and nice_cov is not None:
        return round(0.45 * norm_retrieval + 0.45 * req_cov + 0.10 * nice_cov, 4)
    if req_cov is not None:
        return round(0.50 * norm_retrieval + 0.50 * req_cov, 4)
    if nice_cov is not None:
        return round(0.85 * norm_retrieval + 0.15 * nice_cov, 4)
    return round(norm_retrieval, 4)


class JobMatcher:
    """Runs hybrid retrieval against a parsed JD with deterministic skill scoring and filter relaxation."""

    def __init__(self, retriever: CandidateRetrieverProtocol) -> None:
        self._retriever = retriever

    def match(
        self,
        jd: ParsedJobDescription,
        *,
        top_k: int = 5,
        min_candidates: int = 1,
        allow_relaxation: bool = True,
    ) -> MatchResult:
        if top_k < 1:
            raise ValueError("top_k must be >= 1.")
        if min_candidates < 1:
            raise ValueError("min_candidates must be >= 1.")

        ladder = _build_filter_ladder(jd)
        if not allow_relaxation:
            ladder = ladder[:1]

        chosen_stage = ladder[0][0]
        chosen_relaxed = ladder[0][2]
        chosen_result: RetrievalResult | None = None

        for stage_name, flt, relaxed in ladder:
            res = self._retriever.search_candidates(jd.search_query, top_k=top_k, filters=flt)
            chosen_stage = stage_name
            chosen_relaxed = relaxed
            chosen_result = res
            if len(res.candidates) >= min_candidates:
                break

        assert chosen_result is not None
        candidates = chosen_result.candidates
        max_ret = max((c.score for c in candidates), default=0.0)

        records: list[CandidateMatchRecord] = []
        for cand in candidates:
            matched_req, missing_req, req_cov = _compute_skill_overlap(
                jd.required_skills, jd.required_skills_display, cand.skills
            )
            matched_nice, missing_nice, nice_cov = _compute_skill_overlap(
                jd.nice_to_have_skills, jd.nice_to_have_skills_display, cand.skills
            )

            meets_years: bool | None = None
            years_gap: float | None = None
            if jd.min_years_experience is not None:
                if cand.has_years_experience and cand.years_experience is not None:
                    meets_years = cand.years_experience >= jd.min_years_experience
                    years_gap = max(0.0, round(jd.min_years_experience - cand.years_experience, 2))

            norm_ret = round(cand.score / max_ret, 4) if max_ret > 0 else 0.0
            composite = _score_candidate(norm_ret, req_cov, nice_cov)

            records.append(
                CandidateMatchRecord(
                    candidate=cand,
                    retrieval_score=round(cand.score, 4),
                    normalized_retrieval_score=norm_ret,
                    match_score=composite,
                    required_coverage=req_cov,
                    nice_to_have_coverage=nice_cov,
                    matched_required=matched_req,
                    missing_required=missing_req,
                    matched_nice_to_have=matched_nice,
                    missing_nice_to_have=missing_nice,
                    meets_years_requirement=meets_years,
                    years_gap=years_gap,
                    relaxed_fields=chosen_relaxed,
                )
            )

        records.sort(key=lambda r: (-r.match_score, -r.retrieval_score, r.candidate.candidate_id))
        return MatchResult(
            jd=jd,
            applied_stage=chosen_stage,
            applied_filter_expr=chosen_result.filter_expr,
            relaxed_fields=chosen_relaxed,
            total_chunks_retrieved=chosen_result.total_chunks_retrieved,
            matches=tuple(records[:top_k]),
        )