"""CLI runner to parse a job description, retrieve candidates, and print grounded rankings."""

from __future__ import annotations

import argparse
import contextlib
import json
import logging
import re
import sys
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from talent_pro.llm.base import LLMClientError
from talent_pro.llm.factory import create_llm_client
from talent_pro.rag import (
    CandidateExplainer,
    JobMatcher,
    MatchResult,
    ParsedJobDescription,
    RankedCandidateReport,
    ScopeCheckResult,
    check_query_scope,
    parse_job_description,
)
from talent_pro.retrieval import HybridResumeRetriever

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_DASH_RE = re.compile(r"[\u2010-\u2015\u2212]")
_WS_RE = re.compile(r"\s+")


def _norm_text(text: str) -> str:
    return _WS_RE.sub(" ", _DASH_RE.sub("-", text)).strip().lower()


def _load_jd_text(jd_inline: str | None, jd_file: str | None) -> str:
    if jd_inline is not None:
        raw = jd_inline
    elif jd_file == "-":
        raw = sys.stdin.read()
    else:
        path = Path(jd_file or "").expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"JD file not found: {path}")
        raw = path.read_text(encoding="utf-8")

    cleaned = raw.strip()
    if not cleaned:
        raise ValueError("Job description text must not be empty.")
    return cleaned


def _build_chunk_index(match_res: MatchResult) -> dict[str, dict[str, str]]:
    return {
        rec.candidate.candidate_id: {
            chunk.chunk_id: _norm_text(chunk.text)
            for chunk in rec.candidate.matched_chunks
        }
        for rec in match_res.matches
    }


def _serialize_report(
    parsed: ParsedJobDescription,
    match_res: MatchResult,
    report: RankedCandidateReport,
) -> dict[str, Any]:
    records_by_id = {rec.candidate.candidate_id: rec for rec in match_res.matches}
    chunk_index = _build_chunk_index(match_res)

    jd_warnings = list(parsed.warnings)
    if not parsed.required_skills and not parsed.nice_to_have_skills:
        jd_warnings.append(
            "No required or nice-to-have skills were extracted from the JD; "
            "results reflect broad semantic retrieval."
        )

    evaluations: list[dict[str, Any]] = []
    for ev in report.evaluations:
        rec = records_by_id.get(ev.candidate_id)
        cand_chunks = chunk_index.get(ev.candidate_id, {})

        citations = []
        for cite in ev.evidence:
            norm_quote = _norm_text(cite.quote)
            raw_chunk = cand_chunks.get(cite.chunk_id, "")
            exact = bool(norm_quote) and norm_quote in raw_chunk
            citations.append(
                {
                    "chunk_id": cite.chunk_id,
                    "section_type": cite.section_type,
                    "quote": cite.quote,
                    "relevance": cite.relevance,
                    "exact_match": exact,
                }
            )

        evaluations.append(
            {
                "candidate_id": ev.candidate_id,
                "candidate_name": ev.candidate_name,
                "source_file": ev.source_file,
                "fit_score": ev.fit_score,
                "verdict": ev.verdict,
                "explanation_source": ev.explanation_source,
                "match_score": ev.match_score,
                "retrieval_score": ev.retrieval_score,
                "years_experience": ev.years_experience,
                "seniority_level": ev.seniority_level,
                "location": ev.location_display,
                "meets_years_requirement": rec.meets_years_requirement if rec else None,
                "years_gap": rec.years_gap if rec else None,
                "required_coverage": rec.required_coverage if rec else None,
                "nice_to_have_coverage": rec.nice_to_have_coverage if rec else None,
                "matched_required": list(rec.matched_required if rec else ev.matched_required),
                "missing_required": list(rec.missing_required if rec else ev.missing_required),
                "matched_nice_to_have": list(
                    rec.matched_nice_to_have if rec else ev.matched_nice_to_have
                ),
                "missing_nice_to_have": list(rec.missing_nice_to_have if rec else ()),
                "matched_sections": list(rec.candidate.matched_sections) if rec else [],
                "summary": ev.summary,
                "strengths": list(ev.strengths),
                "gaps": list(ev.gaps),
                "evidence": citations,
            }
        )

    return {
        "parsed_jd": {
            "role_title": parsed.role_title,
            "parse_source": parsed.parse_source,
            "required_skills": list(parsed.required_skills_display),
            "nice_to_have_skills": list(parsed.nice_to_have_skills_display),
            "seniority_levels": list(parsed.seniority_levels),
            "min_years_experience": parsed.min_years_experience,
            "max_years_experience": parsed.max_years_experience,
            "location": parsed.location_display,
            "remote_allowed": parsed.remote_allowed,
            "search_query": parsed.search_query,
            "warnings": jd_warnings,
        },
        "retrieval": {
            "applied_stage": match_res.applied_stage,
            "relaxed_fields": list(match_res.relaxed_fields),
            "applied_filter_expr": match_res.applied_filter_expr,
            "total_chunks_retrieved": match_res.total_chunks_retrieved,
        },
        "explanation_source": report.explanation_source,
        "warnings": list(report.warnings),
        "total_candidates": len(evaluations),
        "evaluations": evaluations,
    }


def _serialize_out_of_scope(scope: ScopeCheckResult) -> dict[str, Any]:
    return {
        "in_scope": False,
        "scope_reason": scope.reason,
        "scope_source": scope.source,
        "scope_message": scope.message,
        "capabilities": list(scope.capabilities),
        "parsed_jd": {
            "role_title": None,
            "parse_source": f"scope_guard:{scope.source}",
            "required_skills": [],
            "nice_to_have_skills": [],
            "seniority_levels": [],
            "min_years_experience": None,
            "max_years_experience": None,
            "location": None,
            "remote_allowed": False,
            "search_query": "",
            "warnings": [],
        },
        "retrieval": {
            "applied_stage": "out_of_scope",
            "relaxed_fields": [],
            "applied_filter_expr": None,
            "total_chunks_retrieved": 0,
        },
        "explanation_source": "scope_guard",
        "warnings": [],
        "total_candidates": 0,
        "evaluations": [],
    }


def _print_out_of_scope_report(data: dict[str, Any]) -> None:
    print("=== Out of Scope ===")
    print(data["scope_message"])
    print("\nWhat TalentPro can help you with:")
    for item in data["capabilities"]:
        print(f"  - {item}")


def _print_text_report(data: dict[str, Any]) -> None:
    jd = data["parsed_jd"]
    ret = data["retrieval"]

    print("=== Parsed JD ===")
    print(f"Title     : {jd['role_title'] or '(unstated)'}  [src={jd['parse_source']}]")
    print(f"Required  : {jd['required_skills'] or '[]'}")
    print(f"Nice      : {jd['nice_to_have_skills'] or '[]'}")
    years_str = (
        f"min={jd['min_years_experience']}"
        + (f", max={jd['max_years_experience']}" if jd["max_years_experience"] is not None else "")
        if jd["min_years_experience"] is not None or jd["max_years_experience"] is not None
        else "(unstated)"
    )
    print(
        f"Constraints: years={years_str} | seniority={jd['seniority_levels'] or '[]'} "
        f"| location={jd['location'] or '(unstated)'} | remote_allowed={jd['remote_allowed']}"
    )
    if jd["warnings"]:
        print(f"Warnings  : {jd['warnings']}")

    print("\n=== Retrieval ===")
    print(
        f"Stage     : {ret['applied_stage']} | relaxed={ret['relaxed_fields']} "
        f"| chunks={ret['total_chunks_retrieved']}"
    )
    print(f"Filter    : {ret['applied_filter_expr'] or '(none)'}")

    print(
        f"\n=== Ranked Candidates ({data['total_candidates']}, "
        f"explain_src={data['explanation_source']}) ==="
    )
    if data["warnings"]:
        print(f"Warnings  : {data['warnings']}")

    if not data["evaluations"]:
        print("No matching candidates found.")
        return

    for idx, ev in enumerate(data["evaluations"], 1):
        name = ev["candidate_name"] or ev["source_file"] or ev["candidate_id"][:8]
        years_disp = f"{ev['years_experience']} yrs" if ev["years_experience"] is not None else "unknown yrs"
        loc_disp = ev["location"] or "unknown location"

        print(
            f"\n{idx}. [{ev['fit_score']}/100 | {ev['verdict']}] {name} "
            f"({years_disp}, {ev['seniority_level']}, {loc_disp}) [src={ev['explanation_source']}]"
        )
        print(
            f"   scores  : match={ev['match_score']:.4f} | retrieval={ev['retrieval_score']:.4f} "
            f"| secs={ev['matched_sections']}"
        )
        print(f"   required: matched={ev['matched_required']} | missing={ev['missing_required']}")
        if ev["matched_nice_to_have"] or ev["missing_nice_to_have"]:
            print(
                f"   nice    : matched={ev['matched_nice_to_have']} | missing={ev['missing_nice_to_have']}"
            )
        print(f"   summary : {ev['summary']}")
        if ev["strengths"]:
            print("   strengths:")
            for item in ev["strengths"]:
                print(f"     + {item}")
        if ev["gaps"]:
            print("   gaps:")
            for item in ev["gaps"]:
                print(f"     - {item}")
        if ev["evidence"]:
            print("   evidence:")
            for cite in ev["evidence"]:
                print(
                    f"     [{cite['section_type']} | {cite['chunk_id'][:8]} "
                    f"| exact={cite['exact_match']}] {cite['quote']}"
                )
                if cite["relevance"]:
                    print(f"       -> {cite['relevance']}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Match indexed resumes in Zilliz Cloud against a job description."
    )
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument("--jd", help="Inline job description text.")
    input_group.add_argument(
        "--jd-file",
        help="Path to a .txt/.md job description file, or '-' to read from stdin.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Maximum number of ranked candidates to return (default: 5).",
    )
    parser.add_argument(
        "--min-candidates",
        type=int,
        default=1,
        help="Minimum candidates required before stopping filter relaxation (default: 1).",
    )
    parser.add_argument(
        "--no-relax",
        action="store_true",
        help="Disable filter relaxation and run only the strict filter stage.",
    )
    parser.add_argument(
        "--provider",
        choices=("groq", "gemini", "ollama"),
        default=None,
        help="LLM provider override (defaults to LLM_PROVIDER in .env, else groq).",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Optional model override for the selected LLM provider.",
    )
    parser.add_argument(
        "--heuristic-only",
        action="store_true",
        help="Skip LLM calls and use deterministic JD parsing and scoring.",
    )
    parser.add_argument(
        "--no-fallback",
        action="store_true",
        help="Fail instead of falling back to heuristics if an LLM call errors.",
    )
    parser.add_argument(
        "--json",
        dest="as_json",
        action="store_true",
        help="Emit pure JSON to stdout (routes status logs to stderr).",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Optional path to write the JSON report to disk.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.top_k < 1 or args.min_candidates < 1:
        print("Error: --top-k and --min-candidates must be >= 1.", file=sys.stderr)
        return 2
    if args.heuristic_only and args.no_fallback:
        print("Error: --heuristic-only cannot be combined with --no-fallback.", file=sys.stderr)
        return 2

    logging.basicConfig(
        level=logging.WARNING if args.as_json else logging.INFO,
        format="%(levelname)s | %(name)s | %(message)s",
        stream=sys.stderr,
    )

    load_dotenv(_PROJECT_ROOT / ".env", override=False)

    try:
        jd_text = _load_jd_text(args.jd, args.jd_file)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    llm_client = None
    if not args.heuristic_only:
        try:
            llm_client = create_llm_client(args.provider, model=args.model)
        except LLMClientError as exc:
            print(f"LLM initialization error: {exc}", file=sys.stderr)
            return 1

    allow_fallback = not args.no_fallback

    scope = check_query_scope(jd_text, llm_client=llm_client)
    if not scope.in_scope:
        payload = _serialize_out_of_scope(scope)
        if args.output:
            out_path = Path(args.output).expanduser()
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        if args.as_json:
            print(json.dumps(payload, indent=2, ensure_ascii=False))
        else:
            _print_out_of_scope_report(payload)
        return 0

    stdout_target = sys.stderr if args.as_json else sys.stdout
    with contextlib.redirect_stdout(stdout_target):
        parsed = parse_job_description(
            jd_text,
            llm_client=llm_client,
            allow_heuristic_fallback=allow_fallback,
        )
        with HybridResumeRetriever() as retriever:
            match_res = JobMatcher(retriever).match(
                parsed,
                top_k=args.top_k,
                min_candidates=args.min_candidates,
                allow_relaxation=not args.no_relax,
            )
        report = CandidateExplainer(llm_client=llm_client).explain(
            match_res,
            allow_heuristic_fallback=allow_fallback,
        )

    payload = _serialize_report(parsed, match_res, report)

    if args.output:
        out_path = Path(args.output).expanduser()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    if args.as_json:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        _print_text_report(payload)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())