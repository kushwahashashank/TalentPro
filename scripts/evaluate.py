"""Evaluate TalentPro JD parsing, hybrid retrieval, filter relaxation, and citation grounding."""

from __future__ import annotations

import argparse
import contextlib
import json
import logging
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from dotenv import load_dotenv

from talent_pro.llm.base import LLMClientError
from talent_pro.llm.factory import create_llm_client
from talent_pro.rag import (
    CandidateExplainer,
    JobMatcher,
    MatchResult,
    ParsedJobDescription,
    RankedCandidateReport,
    canonicalize_skill,
    parse_job_description,
)
from talent_pro.retrieval import HybridResumeRetriever

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_DEFAULT_DATASET = _PROJECT_ROOT / "data" / "eval" / "golden_dataset.json"
_DASH_RE = re.compile(r"[\u2010-\u2015\u2212]")
_WS_RE = re.compile(r"\s+")


@dataclass(frozen=True)
class EvalCase:
    id: str
    jd_text: str
    expected_relevant: tuple[str, ...] = ()
    expected_top_1: tuple[str, ...] = ()
    excluded_candidates: tuple[str, ...] = ()
    expected_required_skills: tuple[str, ...] = ()
    expected_remote_allowed: bool | None = None
    expected_stages: tuple[str, ...] = ()
    expected_relaxed_contains: tuple[str, ...] = ()
    expected_relaxed_exact: tuple[str, ...] | None = None
    notes: str = ""


def _norm_text(text: str) -> str:
    return _WS_RE.sub(" ", _DASH_RE.sub("-", text)).strip().lower()


def _load_cases(path: Path, selected_ids: Sequence[str] = ()) -> list[EvalCase]:
    if not path.is_file():
        raise FileNotFoundError(f"Golden dataset not found: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    raw_cases = payload.get("cases") if isinstance(payload, Mapping) else payload
    if not isinstance(raw_cases, list):
        raise ValueError("Golden dataset must be a list or an object with a 'cases' list.")

    cases: list[EvalCase] = []
    for item in raw_cases:
        if not isinstance(item, Mapping):
            continue
        case_id = str(item.get("id") or "").strip()
        jd_text = str(item.get("jd_text") or "").strip()
        if not case_id or not jd_text:
            raise ValueError("Each eval case requires non-empty 'id' and 'jd_text'.")
        rel_exact = item.get("expected_relaxed_exact")
        cases.append(
            EvalCase(
                id=case_id,
                jd_text=jd_text,
                expected_relevant=tuple(str(x) for x in (item.get("expected_relevant") or [])),
                expected_top_1=tuple(str(x) for x in (item.get("expected_top_1") or [])),
                excluded_candidates=tuple(str(x) for x in (item.get("excluded_candidates") or [])),
                expected_required_skills=tuple(
                    str(x) for x in (item.get("expected_required_skills") or [])
                ),
                expected_remote_allowed=item.get("expected_remote_allowed"),
                expected_stages=tuple(str(x) for x in (item.get("expected_stages") or [])),
                expected_relaxed_contains=tuple(
                    str(x) for x in (item.get("expected_relaxed_contains") or [])
                ),
                expected_relaxed_exact=(
                    tuple(str(x) for x in rel_exact) if isinstance(rel_exact, list) else None
                ),
                notes=str(item.get("notes") or ""),
            )
        )

    if selected_ids:
        wanted = set(selected_ids)
        cases = [c for c in cases if c.id in wanted]
        missing = sorted(wanted - {c.id for c in cases})
        if missing:
            raise ValueError(f"Unknown eval case id(s): {missing}")
    if not cases:
        raise ValueError("No eval cases loaded.")
    return cases


def _match_candidate_ref(ref: str, candidate_name: str | None, source_file: str | None) -> bool:
    target = _norm_text(ref)
    if not target:
        return False
    name = _norm_text(candidate_name or "")
    src = _norm_text(source_file or "")
    return target in name or target in src


def _score_retrieval(
    case: EvalCase,
    ranked_candidates: Sequence[tuple[str | None, str | None]],
) -> dict[str, Any]:
    if not case.expected_relevant:
        hit_top_1 = None
        if case.expected_top_1:
            hit_top_1 = bool(ranked_candidates) and any(
                _match_candidate_ref(ref, ranked_candidates[0][0], ranked_candidates[0][1])
                for ref in case.expected_top_1
            )
        violated_exclusions = [
            name or src or "unknown"
            for name, src in ranked_candidates
            if any(_match_candidate_ref(exc, name, src) for exc in case.excluded_candidates)
        ]
        return {
            "recall_at_k": None,
            "precision_at_returned": None,
            "hit_at_k": None,
            "mrr": None,
            "top1_hit": hit_top_1,
            "matched_expected": [],
            "missed_expected": [],
            "violated_exclusions": violated_exclusions,
            "exclusion_ok": len(violated_exclusions) == 0,
        }

    matched_expected: list[str] = []
    missed_expected: list[str] = []
    for ref in case.expected_relevant:
        if any(_match_candidate_ref(ref, name, src) for name, src in ranked_candidates):
            matched_expected.append(ref)
        else:
            missed_expected.append(ref)

    relevant_returned = sum(
        1
        for name, src in ranked_candidates
        if any(_match_candidate_ref(ref, name, src) for ref in case.expected_relevant)
    )
    first_rel_rank: int | None = None
    for rank, (name, src) in enumerate(ranked_candidates, 1):
        if any(_match_candidate_ref(ref, name, src) for ref in case.expected_relevant):
            first_rel_rank = rank
            break

    recall = len(matched_expected) / len(case.expected_relevant)
    precision_ret = relevant_returned / len(ranked_candidates) if ranked_candidates else 0.0
    mrr = (1.0 / first_rel_rank) if first_rel_rank is not None else 0.0
    hit_at_k = 1.0 if matched_expected else 0.0

    top1_hit: bool | None = None
    if case.expected_top_1:
        top1_hit = bool(ranked_candidates) and any(
            _match_candidate_ref(ref, ranked_candidates[0][0], ranked_candidates[0][1])
            for ref in case.expected_top_1
        )

    violated_exclusions = [
        name or src or "unknown"
        for name, src in ranked_candidates
        if any(_match_candidate_ref(exc, name, src) for exc in case.excluded_candidates)
    ]

    return {
        "recall_at_k": round(recall, 4),
        "precision_at_returned": round(precision_ret, 4),
        "hit_at_k": hit_at_k,
        "mrr": round(mrr, 4),
        "top1_hit": top1_hit,
        "matched_expected": matched_expected,
        "missed_expected": missed_expected,
        "violated_exclusions": violated_exclusions,
        "exclusion_ok": len(violated_exclusions) == 0,
    }


def _score_citations(
    evaluations: Sequence[Any],
    chunk_index: Mapping[str, Mapping[str, str]],
) -> dict[str, Any]:
    total = 0
    valid_chunk_ids = 0
    exact_matches = 0
    ellipses = 0
    details: list[dict[str, Any]] = []

    for ev in evaluations:
        cand_chunks = chunk_index.get(ev.candidate_id, {})
        for cite in ev.evidence:
            total += 1
            raw_chunk = cand_chunks.get(cite.chunk_id)
            chunk_ok = raw_chunk is not None
            norm_quote = _norm_text(cite.quote)
            exact_ok = chunk_ok and bool(norm_quote) and (norm_quote in raw_chunk)
            has_ellipsis = ("..." in cite.quote) or ("…" in cite.quote)
            if chunk_ok:
                valid_chunk_ids += 1
            if exact_ok:
                exact_matches += 1
            if has_ellipsis:
                ellipses += 1
            if not exact_ok:
                details.append(
                    {
                        "candidate": ev.candidate_name or ev.candidate_id[:8],
                        "chunk_id": cite.chunk_id[:8],
                        "chunk_valid": chunk_ok,
                        "has_ellipsis": has_ellipsis,
                        "quote_preview": cite.quote[:100],
                    }
                )

    return {
        "total": total,
        "valid_chunk_ids": valid_chunk_ids,
        "exact_matches": exact_matches,
        "ellipsis_count": ellipses,
        "chunk_valid_rate": round(valid_chunk_ids / total, 4) if total else None,
        "exact_match_rate": round(exact_matches / total, 4) if total else None,
        "non_exact_samples": details,
    }


def _score_case(
    case: EvalCase,
    parsed: ParsedJobDescription,
    match_res: MatchResult,
    report: RankedCandidateReport,
) -> dict[str, Any]:
    ranked_pairs = [(ev.candidate_name, ev.source_file) for ev in report.evaluations]
    retrieval_metrics = _score_retrieval(case, ranked_pairs)

    chunk_index = {
        rec.candidate.candidate_id: {
            ch.chunk_id: _norm_text(ch.text) for ch in rec.candidate.matched_chunks
        }
        for rec in match_res.matches
    }
    citation_metrics = _score_citations(report.evaluations, chunk_index)

    req_skill_recall: float | None = None
    missing_req_skills: list[str] = []
    if case.expected_required_skills:
        parsed_canon = {canonicalize_skill(s) for s in parsed.required_skills}
        missing_req_skills = [
            s for s in case.expected_required_skills if canonicalize_skill(s) not in parsed_canon
        ]
        matched_cnt = len(case.expected_required_skills) - len(missing_req_skills)
        req_skill_recall = round(matched_cnt / len(case.expected_required_skills), 4)

    remote_ok = (
        parsed.remote_allowed == case.expected_remote_allowed
        if case.expected_remote_allowed is not None
        else None
    )
    stage_ok = (
        match_res.applied_stage in case.expected_stages
        if case.expected_stages
        else None
    )
    relaxed_set = set(match_res.relaxed_fields)
    relaxed_ok: bool | None = None
    if case.expected_relaxed_exact is not None:
        relaxed_ok = relaxed_set == set(case.expected_relaxed_exact)
    elif case.expected_relaxed_contains:
        relaxed_ok = set(case.expected_relaxed_contains).issubset(relaxed_set)

    return {
        "id": case.id,
        "parse_source": parsed.parse_source,
        "explain_source": report.explanation_source,
        "role_title": parsed.role_title,
        "parsed_required_skills": list(parsed.required_skills_display),
        "missing_expected_required_skills": missing_req_skills,
        "required_skill_recall": req_skill_recall,
        "parsed_remote_allowed": parsed.remote_allowed,
        "remote_ok": remote_ok,
        "applied_stage": match_res.applied_stage,
        "expected_stages": list(case.expected_stages),
        "stage_ok": stage_ok,
        "relaxed_fields": list(match_res.relaxed_fields),
        "relaxed_ok": relaxed_ok,
        "ranked_candidates": [
            {
                "name": ev.candidate_name or ev.source_file or ev.candidate_id[:8],
                "fit_score": ev.fit_score,
                "verdict": ev.verdict,
            }
            for ev in report.evaluations
        ],
        "retrieval": retrieval_metrics,
        "citations": citation_metrics,
        "warnings": list(parsed.warnings) + list(report.warnings),
    }


def _mean(values: Sequence[float | None]) -> float | None:
    present = [v for v in values if v is not None]
    return round(sum(present) / len(present), 4) if present else None


def _rate(flags: Sequence[bool | None]) -> float | None:
    present = [1.0 if f else 0.0 for f in flags if f is not None]
    return round(sum(present) / len(present), 4) if present else None


def _aggregate_summary(results: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    total_cites = sum(r["citations"]["total"] for r in results)
    exact_cites = sum(r["citations"]["exact_matches"] for r in results)
    valid_cites = sum(r["citations"]["valid_chunk_ids"] for r in results)
    ellipsis_cites = sum(r["citations"]["ellipsis_count"] for r in results)

    return {
        "total_cases": len(results),
        "mean_recall_at_k": _mean([r["retrieval"]["recall_at_k"] for r in results]),
        "mean_precision_at_returned": _mean(
            [r["retrieval"]["precision_at_returned"] for r in results]
        ),
        "hit_rate_at_k": _mean([r["retrieval"]["hit_at_k"] for r in results]),
        "mrr": _mean([r["retrieval"]["mrr"] for r in results]),
        "top1_accuracy": _rate([r["retrieval"]["top1_hit"] for r in results]),
        "exclusion_pass_rate": _rate([r["retrieval"]["exclusion_ok"] for r in results]),
        "required_skill_recall": _mean([r["required_skill_recall"] for r in results]),
        "remote_flag_accuracy": _rate([r["remote_ok"] for r in results]),
        "stage_accuracy": _rate([r["stage_ok"] for r in results]),
        "relaxed_fields_accuracy": _rate([r["relaxed_ok"] for r in results]),
        "citations_total": total_cites,
        "citation_chunk_valid_rate": (
            round(valid_cites / total_cites, 4) if total_cites else None
        ),
        "citation_exact_match_rate": (
            round(exact_cites / total_cites, 4) if total_cites else None
        ),
        "citation_ellipsis_count": ellipsis_cites,
    }


def _fmt_opt(val: float | None) -> str:
    return f"{val:.3f}" if val is not None else "n/a"


def _fmt_bool(val: bool | None) -> str:
    if val is None:
        return "-"
    return "PASS" if val else "FAIL"


def _print_text_summary(payload: Mapping[str, Any]) -> None:
    s = payload["summary"]
    print(f"=== Evaluation Report (mode={payload['mode']}, top_k={payload['top_k']}) ===")
    for r in payload["cases"]:
        ret = r["retrieval"]
        cit = r["citations"]
        names = [f"{c['name']}({c['fit_score']})" for c in r["ranked_candidates"]]
        print(
            f"\n[{r['id']}] parse={r['parse_source']} explain={r['explain_source']} | "
            f"stage={r['applied_stage']}({_fmt_bool(r['stage_ok'])}) "
            f"relaxed={r['relaxed_fields']}({_fmt_bool(r['relaxed_ok'])}) "
            f"remote={r['parsed_remote_allowed']}({_fmt_bool(r['remote_ok'])})"
        )
        print(
            f"  metrics : recall={_fmt_opt(ret['recall_at_k'])} "
            f"prec_ret={_fmt_opt(ret['precision_at_returned'])} "
            f"mrr={_fmt_opt(ret['mrr'])} top1={_fmt_bool(ret['top1_hit'])} "
            f"excl={_fmt_bool(ret['exclusion_ok'])} "
            f"jd_skills={_fmt_opt(r['required_skill_recall'])} "
            f"cite_exact={cit['exact_matches']}/{cit['total']} (ellipsis={cit['ellipsis_count']})"
        )
        print(f"  ranked  : {names}")
        if r["missing_expected_required_skills"]:
            print(f"  jd_miss : {r['missing_expected_required_skills']}")
        if ret["missed_expected"]:
            print(f"  missed  : {ret['missed_expected']}")
        if ret["violated_exclusions"]:
            print(f"  excl_hit: {ret['violated_exclusions']}")
        if cit["non_exact_samples"]:
            for sample in cit["non_exact_samples"]:
                print(
                    f"  cite_fix: {sample['candidate']} [{sample['chunk_id']}] "
                    f"valid={sample['chunk_valid']} ellipsis={sample['has_ellipsis']} "
                    f"quote={sample['quote_preview']!r}"
                )
        if r["warnings"]:
            print(f"  warnings: {r['warnings']}")

    print("\n=== Aggregate Summary ===")
    print(f"Cases                  : {s['total_cases']}")
    print(f"Mean Recall@k          : {_fmt_opt(s['mean_recall_at_k'])}")
    print(f"Mean Precision(ret)    : {_fmt_opt(s['mean_precision_at_returned'])}")
    print(f"Hit Rate@k             : {_fmt_opt(s['hit_rate_at_k'])}")
    print(f"MRR                    : {_fmt_opt(s['mrr'])}")
    print(f"Top-1 Accuracy         : {_fmt_opt(s['top1_accuracy'])}")
    print(f"Exclusion Pass Rate    : {_fmt_opt(s['exclusion_pass_rate'])}")
    print(f"JD Req Skill Recall    : {_fmt_opt(s['required_skill_recall'])}")
    print(f"Remote Flag Accuracy   : {_fmt_opt(s['remote_flag_accuracy'])}")
    print(f"Stage Accuracy         : {_fmt_opt(s['stage_accuracy'])}")
    print(f"Relaxed Fields Accuracy: {_fmt_opt(s['relaxed_fields_accuracy'])}")
    print(
        f"Citation Chunk Valid   : {_fmt_opt(s['citation_chunk_valid_rate'])} "
        f"(total={s['citations_total']})"
    )
    print(
        f"Citation Exact Match   : {_fmt_opt(s['citation_exact_match_rate'])} "
        f"(ellipses={s['citation_ellipsis_count']})"
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run TalentPro golden-dataset evaluation against Zilliz Cloud."
    )
    parser.add_argument(
        "--dataset",
        default=str(_DEFAULT_DATASET),
        help=f"Path to golden dataset JSON (default: {_DEFAULT_DATASET}).",
    )
    parser.add_argument(
        "--case",
        action="append",
        default=[],
        help="Run only the specified case id (repeatable).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Top-k candidates evaluated per JD (default: 5).",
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
        help="Skip all LLM calls (fast deterministic retrieval + heuristic eval).",
    )
    parser.add_argument(
        "--no-explain-llm",
        action="store_true",
        help="Use LLM for JD parsing only; skip LLM ranking/explanation calls.",
    )
    parser.add_argument(
        "--sleep-seconds",
        type=float,
        default=0.0,
        help="Optional pause between cases to ease provider rate limits (e.g., 2.0).",
    )
    parser.add_argument(
        "--min-recall",
        type=float,
        default=None,
        help="Optional exit-code-1 gate for mean Recall@k (0.0-1.0).",
    )
    parser.add_argument(
        "--min-citation-exact",
        type=float,
        default=None,
        help="Optional exit-code-1 gate for citation exact-match rate (0.0-1.0).",
    )
    parser.add_argument(
        "--json",
        dest="as_json",
        action="store_true",
        help="Emit pure JSON to stdout (routes logs to stderr).",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Optional path to write the JSON evaluation report.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.top_k < 1:
        print("Error: --top-k must be >= 1.", file=sys.stderr)
        return 2
    if args.sleep_seconds < 0:
        print("Error: --sleep-seconds must be >= 0.", file=sys.stderr)
        return 2

    logging.basicConfig(
        level=logging.WARNING if args.as_json else logging.INFO,
        format="%(levelname)s | %(name)s | %(message)s",
        stream=sys.stderr,
    )
    load_dotenv(_PROJECT_ROOT / ".env", override=False)

    try:
        cases = _load_cases(Path(args.dataset).expanduser(), selected_ids=args.case)
    except (FileNotFoundError, ValueError, json.JSONDecodeError) as exc:
        print(f"Dataset error: {exc}", file=sys.stderr)
        return 2

    parse_llm = None
    explain_llm = None
    if not args.heuristic_only:
        try:
            parse_llm = create_llm_client(args.provider, model=args.model)
        except LLMClientError as exc:
            print(f"LLM initialization error: {exc}", file=sys.stderr)
            return 1
        if not args.no_explain_llm:
            explain_llm = parse_llm

    mode = (
        "heuristic_only"
        if args.heuristic_only
        else ("llm_parse_only" if args.no_explain_llm else "full_llm")
    )

    case_results: list[dict[str, Any]] = []
    stdout_target = sys.stderr if args.as_json else sys.stdout
    with contextlib.redirect_stdout(stdout_target):
        with HybridResumeRetriever() as retriever:
            matcher = JobMatcher(retriever)
            explainer = CandidateExplainer(llm_client=explain_llm)
            for idx, case in enumerate(cases):
                if idx > 0 and args.sleep_seconds > 0:
                    time.sleep(args.sleep_seconds)
                parsed = parse_job_description(
                    case.jd_text,
                    llm_client=parse_llm,
                    allow_heuristic_fallback=True,
                )
                match_res = matcher.match(parsed, top_k=args.top_k)
                if explain_llm is not None and args.sleep_seconds > 0:
                    time.sleep(args.sleep_seconds)
                report = explainer.explain(match_res, allow_heuristic_fallback=True)
                case_results.append(_score_case(case, parsed, match_res, report))

    payload = {
        "mode": mode,
        "dataset": str(Path(args.dataset).expanduser()),
        "top_k": args.top_k,
        "summary": _aggregate_summary(case_results),
        "cases": case_results,
    }

    if args.output:
        out_path = Path(args.output).expanduser()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )

    if args.as_json:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        _print_text_summary(payload)

    summary = payload["summary"]
    failed_gates: list[str] = []
    if (
        args.min_recall is not None
        and summary["mean_recall_at_k"] is not None
        and summary["mean_recall_at_k"] < args.min_recall
    ):
        failed_gates.append(
            f"mean_recall_at_k={summary['mean_recall_at_k']:.3f} < {args.min_recall:.3f}"
        )
    if (
        args.min_citation_exact is not None
        and summary["citation_exact_match_rate"] is not None
        and summary["citation_exact_match_rate"] < args.min_citation_exact
    ):
        failed_gates.append(
            f"citation_exact_match_rate={summary['citation_exact_match_rate']:.3f} "
            f"< {args.min_citation_exact:.3f}"
        )
    if failed_gates:
        print("Threshold check failed: " + "; ".join(failed_gates), file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())