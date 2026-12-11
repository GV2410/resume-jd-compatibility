"""Tests for the application layer: insights, workbench and the PDF report."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import insights, workbench  # noqa: E402
from src.jd_parser import parse_jd  # noqa: E402
from src.pipeline import analyze  # noqa: E402
from src.profiles import build_resume_profile  # noqa: E402
from src.report import build_report  # noqa: E402
from src.semantic_matcher import LexicalFallbackEncoder  # noqa: E402
from src.tfidf_matcher import TfidfMatcher  # noqa: E402

CV = (ROOT / "tests/fixtures/sample_resume.txt").read_text()
JD = (ROOT / "tests/fixtures/sample_jd.txt").read_text()


def _resources():
    return {"encoder": LexicalFallbackEncoder(), "semantic_mode": "lexical_fallback",
            "tfidf": TfidfMatcher(), "bundle": None, "notes": []}


def _result():
    return analyze(CV, JD, _resources())


# ---------------------------------------------------------------- insights

def test_resume_overview_reports_what_was_found():
    ov = insights.resume_overview(build_resume_profile(CV))
    assert ov["n_skills"] > 0 and ov["n_evidenced"] <= ov["n_skills"]
    assert "Experience" in ov["sections_found"] and ov["degree_level"] == 2


def test_jd_overview_separates_required_from_preferred():
    ov = insights.jd_overview(parse_jd(JD))
    assert "SQL" in ov["required_skills"] and "Airflow" in ov["preferred_skills"]
    assert ov["min_years"] == 1 and ov["n_requirements"] >= 1


def test_jd_parse_quality_flags_unsegmented_ads():
    good = insights.jd_parse_quality(parse_jd(JD))
    one_line = insights.jd_parse_quality(parse_jd(" ".join(JD.split("\n"))))
    assert good["unclassified_share"] <= one_line["unclassified_share"] and one_line["message"]


def test_match_table_covers_both_documents():
    table = insights.match_table(_result())
    assert set(table.Status) <= {"Matched", "Partial", "Missing", "Additional"}
    assert (table[table.Status == "Additional"]["In job description"] == "No").all()


def test_alignment_explains_itself_in_words():
    r = _result()
    assert "minimum" in insights.experience_alignment(r)["verdict"].lower()
    assert insights.education_alignment(r)["verdict"]


# ---------------------------------------------------------------- workbench

def test_line_leverage_ranks_lines_by_requirements_supported():
    r = _result()
    lev = workbench.line_leverage(r, _resources()["encoder"])
    assert not lev.empty and set(lev.columns) >= {"Line", "Supports", "Strength"}
    assert lev["Supports"].is_monotonic_decreasing                     # sorted, most useful first
    assert lev["Line"].isin(r["resume_profile"].sentences).all()


def test_dead_weight_is_a_subset_with_no_support():
    lev = workbench.line_leverage(_result(), _resources()["encoder"])
    dead = workbench.dead_weight(lev)
    assert (dead["Supports"] == 0).all() and len(dead) <= len(lev)


def test_uncovered_requirements_put_required_first():
    weak = workbench.uncovered_requirements(_result())
    importances = [m["importance"] for m in weak]
    assert importances == sorted(importances, key=lambda i: {"required": 0, "preferred": 1}.get(i, 2))


def test_score_draft_measures_gain_and_flags_unsupported_claims():
    r = _result()
    out = workbench.score_draft("Built Kubernetes clusters and tuned Airflow DAGs", r,
                                _resources()["encoder"])
    assert set(out["table"].columns) >= {"Requirement", "With this line", "Best line today", "Gain"}
    assert "Airflow" in out["unsupported_skills"]          # not anywhere in the CV
    assert out["table"]["Gain"].is_monotonic_decreasing


def test_score_draft_handles_empty_input():
    out = workbench.score_draft("   ", _result(), _resources()["encoder"])
    assert out["table"].empty and out["covered"] == []


def test_coverage_summary_counts_add_up():
    s = workbench.coverage_summary(_result())
    assert s["strong"] <= s["total"] and s["required_weak"] <= s["total"]


# ---------------------------------------------------------------- report

def test_pdf_report_builds():
    pdf = build_report(_result(), job_title="Junior Data Analyst")
    assert pdf.startswith(b"%PDF") and len(pdf) > 3000
