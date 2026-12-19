from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


def _load_eval_module():
    script_path = Path(__file__).resolve().parents[2] / "scripts" / "evaluate.py"
    spec = importlib.util.spec_from_file_location("talent_pro_evaluate", script_path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


eval_mod = _load_eval_module()


def test_retrieval_metrics_and_exclusions() -> None:
    case = eval_mod.EvalCase(
        id="c1",
        jd_text="Python role",
        expected_relevant=("Sahil Bhatti", "Amandeep Singh Jadoun"),
        expected_top_1=("Sahil Bhatti",),
        excluded_candidates=("Alex Rivera",),
    )
    ranked = [
        ("Sahil Bhatti", "sahil.pdf"),
        ("Alex Rivera", "alex.pdf"),
    ]
    res = eval_mod._score_retrieval(case, ranked)
    assert res["recall_at_k"] == pytest.approx(0.5)
    assert res["precision_at_returned"] == pytest.approx(0.5)
    assert res["mrr"] == pytest.approx(1.0)
    assert res["top1_hit"] is True
    assert res["exclusion_ok"] is False
    assert res["violated_exclusions"] == ["Alex Rivera"]


def test_negative_case_returns_none_for_recall_and_mrr() -> None:
    case = eval_mod.EvalCase(id="neg", jd_text="Rust role", expected_relevant=())
    res = eval_mod._score_retrieval(case, [("Dev A", "a.pdf")])
    assert res["recall_at_k"] is None
    assert res["mrr"] is None
    assert res["exclusion_ok"] is True


def test_citation_scoring_normalizes_hyphens_and_flags_ellipsis() -> None:
    chunk_index = {
        "c1": {"k1": eval_mod._norm_text("Hands-on Python engineering across backend APIs.")}
    }
    evals = [
        SimpleNamespace(
            candidate_id="c1",
            candidate_name="Sahil Bhatti",
            evidence=[
                SimpleNamespace(
                    chunk_id="k1",
                    quote="Hands\u2011on Python engineering",
                ),
                SimpleNamespace(
                    chunk_id="k1",
                    quote="Hands-on ... backend APIs",
                ),
                SimpleNamespace(
                    chunk_id="missing_id",
                    quote="Invented quote",
                ),
            ],
        )
    ]
    cit = eval_mod._score_citations(evals, chunk_index)
    assert cit["total"] == 3
    assert cit["valid_chunk_ids"] == 2
    assert cit["exact_matches"] == 1
    assert cit["ellipsis_count"] == 1
    assert cit["exact_match_rate"] == pytest.approx(1 / 3, abs=1e-4)


def test_aggregate_summary_ignores_none_values() -> None:
    rows = [
        {
            "retrieval": {
                "recall_at_k": 1.0,
                "precision_at_returned": 1.0,
                "hit_at_k": 1.0,
                "mrr": 1.0,
                "top1_hit": True,
                "exclusion_ok": True,
            },
            "required_skill_recall": 1.0,
            "remote_ok": True,
            "stage_ok": True,
            "relaxed_ok": True,
            "citations": {"total": 2, "exact_matches": 2, "valid_chunk_ids": 2, "ellipsis_count": 0},
        },
        {
            "retrieval": {
                "recall_at_k": None,
                "precision_at_returned": None,
                "hit_at_k": None,
                "mrr": None,
                "top1_hit": None,
                "exclusion_ok": True,
            },
            "required_skill_recall": 1.0,
            "remote_ok": True,
            "stage_ok": True,
            "relaxed_ok": True,
            "citations": {"total": 0, "exact_matches": 0, "valid_chunk_ids": 0, "ellipsis_count": 0},
        },
    ]
    summary = eval_mod._aggregate_summary(rows)
    assert summary["mean_recall_at_k"] == pytest.approx(1.0)
    assert summary["top1_accuracy"] == pytest.approx(1.0)
    assert summary["citation_exact_match_rate"] == pytest.approx(1.0)