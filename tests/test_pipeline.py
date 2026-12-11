"""Tests for the research pipeline.

SYNTHETIC DATA WARNING: `synthetic_pairs()` fabricates random numbers purely to
exercise code paths (does the GEE run, does grouped CV avoid leakage, do SHAP
values add up). Nothing computed on it is a research result, and it must never
be written to results/.
"""
import io
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import data_audit, models, statistical_analysis as sa  # noqa: E402
from src.explainability import linear_contributions  # noqa: E402
from src.feature_engineering import _check_no_protected, combine_components  # noqa: E402
from src.info_extraction import (candidate_degree_level, estimate_experience_years,  # noqa: E402
                                 extract_required_years, required_degree_level)
from src.jd_parser import parse_jd  # noqa: E402
from src.parser import extract_text  # noqa: E402
from src.pipeline import analyze, batch_features  # noqa: E402
from src.preprocessing import detect_sections, mask_pii, repair_fused_headers  # noqa: E402
from src.profiles import build_resume_profile  # noqa: E402
from src.sampling import annotation_sheets, pooled_pairs  # noqa: E402
from src.semantic_matcher import LexicalFallbackEncoder, requirement_level_matching  # noqa: E402
from src.skill_extraction import find_skills  # noqa: E402
from src.tfidf_matcher import TfidfMatcher  # noqa: E402

FIX = ROOT / "tests" / "fixtures"
RESUME = (FIX / "sample_resume.txt").read_text()
JD = (FIX / "sample_jd.txt").read_text()


def fallback_resources():
    return {"encoder": LexicalFallbackEncoder(), "semantic_mode": "lexical_fallback",
            "tfidf": TfidfMatcher(), "bundle": None, "notes": []}


def synthetic_pairs(n_jd=30, per_jd=10, seed=0):
    """Random data for code-path tests ONLY (see module docstring)."""
    rng = np.random.default_rng(seed)
    rows = []
    for j in range(n_jd):
        shift = rng.normal(0, 0.5)                     # JD-level effect -> clustering
        for _ in range(per_jd):
            x1, x2 = rng.normal(), rng.normal()
            p = 1 / (1 + np.exp(-(0.8 * x1 + shift)))
            rows.append({"jd_id": f"J{j}", "x1": x1, "x2": x2, "xbin": int(x1 > 0),
                         "y": int(rng.random() < p), "grade": int(rng.integers(0, 3))})
    return pd.DataFrame(rows)


# ------------------------------------------------------------ parsing

def test_docx_and_pdf_extraction(tmp_path):
    import docx
    from reportlab.pdfgen import canvas
    d = docx.Document()
    d.add_paragraph("Skills")
    d.add_paragraph("Python, SQL")
    t = d.add_table(rows=1, cols=2)
    t.cell(0, 0).text, t.cell(0, 1).text = "Tableau", "Excel"
    p = tmp_path / "r.docx"
    d.save(p)
    out = extract_text(p)
    assert "Python, SQL" in out.text and "Tableau | Excel" in out.text

    pdf = tmp_path / "r.pdf"
    c = canvas.Canvas(str(pdf))
    c.drawString(72, 720, "Experience with Python and SQL for data analysis in retail projects.")
    c.save()
    out = extract_text(pdf.read_bytes(), filename="r.pdf")
    assert "Python" in out.text and out.n_pages == 1


def test_unsupported_type():
    with pytest.raises(ValueError):
        extract_text(b"x", filename="r.png")


# ------------------------------------------------------------ preprocessing

def test_pii_masking_keeps_year_ranges():
    text, counts = mask_pii("Asha Rao\nasha@x.com +1 (555) 123-4567\nWorked 2017-2019 at Z")
    assert "[EMAIL]" in text and "[PHONE]" in text and "2017-2019" in text
    assert text.startswith("[NAME]") and counts["phone"] == 1


def test_section_detection_including_fused_headers():
    s = detect_sections("SummaryHighly motivated analyst\nSKILLS Python, SQL\nExperience:\nAnalyst at X")
    assert s["summary"].startswith("Highly") and "Python" in s["skills"] and "Analyst" in s["experience"]
    assert repair_fused_headers("done.ExperienceCompany A") == "done.\nExperienceCompany A"


# ------------------------------------------------------------ info extraction

def test_experience_merges_overlaps():
    est = estimate_experience_years("Jan 2020 - Dec 2021 A\nJun 2021 - Jun 2022 B", reference=date(2025, 1, 1))
    assert est.method == "date_ranges" and abs(est.years - 2.42) < 0.01   # Jan20..Jun22 = 29 months


def test_experience_present_and_fused_to():
    est = estimate_experience_years("05/2017toPresent Analyst", reference=date(2018, 5, 1))
    assert est.years == 1.0


def test_required_years_and_degrees():
    assert extract_required_years("3-5 years of experience with SQL") == 3
    assert extract_required_years("at least two years of relevant experience") == 2
    assert extract_required_years("Founded 15 years ago.") is None
    assert required_degree_level("Bachelor's or Master's degree, or equivalent experience") == (2, True)
    assert candidate_degree_level("Proficient in MS Office") == 0       # "MS" is not a master's
    assert candidate_degree_level("M.Sc. Statistics; B.Sc. Maths") == 3


# ------------------------------------------------------------ skills

@pytest.mark.parametrize("text,expected,absent", [
    ("Strong C++ and C# skills", {"C++", "C#"}, {"C"}),
    ("Led R&D budgeting", {"Budgeting"}, {"R"}),
    ("I excel in teamwork", {"Teamwork"}, {"Excel"}),
    ("Built models in scikit learn and R.", {"scikit-learn", "R"}, set()),
    ("Sales tax filings", {"Taxation"}, {"Sales"}),
])
def test_skill_matching_edge_cases(text, expected, absent):
    found = {c for c, *_ in find_skills(text)}
    assert expected <= found and not (absent & found)


def test_listed_only_skills():
    p = build_resume_profile(RESUME, reference_date=date(2026, 9, 22))
    assert "Tableau" in p.skills.listed_only() and "Python" not in p.skills.listed_only()


# ------------------------------------------------------------ JD parsing

def test_jd_importance_and_boilerplate():
    jd = parse_jd(JD)
    assert jd.skill_importance["SQL"] == "required"
    assert jd.skill_importance["Airflow"] == "preferred"
    assert jd.min_years == 1 and jd.degree_level == 2
    assert all(u.kind == "boilerplate" for u in jd.units if "health insurance" in u.text)
    inline = parse_jd("Requirements: 3+ years of experience with Python")
    assert inline.requirements and inline.requirements[0].importance == "required"


# ------------------------------------------------------------ matching

def test_tfidf_modes():
    m = TfidfMatcher()
    assert 0 <= m.similarity(RESUME, JD) <= 1 and m.mode == "tf_only"
    m.fit([RESUME, JD, "unrelated text about gardening and plants"] * 3)
    assert m.mode == "background_idf" and m.top_jd_terms(JD, 5)


def test_requirement_matching_shapes():
    jd = parse_jd(JD)
    p = build_resume_profile(RESUME)
    matches, sim = requirement_level_matching(jd.requirements, p.sentences, LexicalFallbackEncoder())
    assert sim.shape == (len(jd.requirements), len(p.sentences))
    assert all(m.best_sentence in p.sentences for m in matches)


# ------------------------------------------------------------ features & pipeline

def test_protected_guard():
    with pytest.raises(ValueError):
        _check_no_protected({"candidate_age": 1.0})
    _check_no_protected({"skill_coverage": 1.0, "average_x": 1.0})     # substrings are fine


def test_combine_components_skips_missing():
    assert combine_components({"skill": 80, "semantic": None, "experience": 40}, "equal") == 60.0


def test_analyze_fallback_is_marked_not_semantic():
    out = analyze(RESUME, JD, fallback_resources())
    assert out["components"]["semantic"] is None
    assert np.isnan(out["features"]["req_sim_mean"])
    assert {m["status"] for m in out["requirement_matches"]} == {"Not assessed"}
    assert out["overall_method"] == "equal_weight_provisional"


def test_roadmap_is_truthful():
    out = analyze(RESUME, JD, fallback_resources())
    for item in out["roadmap"]:
        assert "add it to your skills" not in item["detail"].lower()
        if item["priority"] == 1:
            assert "If you have not" in item["detail"]


def test_user_overrides():
    out = analyze(RESUME, JD, fallback_resources(), resume_overrides={"skills": ["Python", "sklearn", "Airflow"]})
    gaps = {g["skill"]: g["status"] for g in out["skill_gaps"]}
    assert gaps["Airflow"] == "Partial"            # user-added, no evidence -> listed only
    assert "scikit-learn" in out["resume_profile"].skills.skills


def test_batch_rejects_fallback_encoder():
    pairs = pd.DataFrame({"r": [RESUME], "j": [JD]})
    with pytest.raises(ValueError):
        batch_features(pairs, "r", "j", LexicalFallbackEncoder(), TfidfMatcher())
    feats = batch_features(pairs, "r", "j", LexicalFallbackEncoder(), TfidfMatcher(), allow_fallback=True)
    assert "comp_skill" in feats.columns


# ------------------------------------------------------------ statistics (synthetic, code paths only)

def test_statistics_run_and_report_fields():
    df = synthetic_pairs()
    r1 = sa.gee_logistic(df, "y", ["x1", "x2"], "jd_id", "H1")
    r2 = sa.cmh_test(df, "xbin", "y", "jd_id", "H5")
    r3 = sa.within_group_permutation_test(df, "x1", "y", "jd_id", n_perm=200, hypothesis="H4")
    r4 = sa.paired_score_comparison(df.assign(s=df.x1, t=df.x2), "s", "t", "grade", "jd_id", n_boot=200)
    res = sa.holm_adjust([r1, r2, r3, r4])
    tab = sa.results_table(res)
    assert {"test", "p_value", "effect", "ci_low", "p_adjusted"} <= set(tab.columns)
    assert all(r.n_groups for r in res)


def test_kappa():
    a = [0, 1, 2, 2, 1, 0, 2, 1]
    est, lo, hi = sa.kappa_with_ci(a, a, n_boot=200)
    assert est == 1.0


# ------------------------------------------------------------ models (synthetic, code paths only)

def test_grouped_cv_has_no_jd_leakage():
    from sklearn.model_selection import StratifiedGroupKFold
    df = synthetic_pairs()
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=0).split(df, df.y, df.jd_id):
        assert not set(df.jd_id.iloc[tr]) & set(df.jd_id.iloc[te])
    oof = models.grouped_oof_predictions(df, ["x1", "x2"], "y", "jd_id")
    assert oof["prob"].notna().all()


def test_linear_shap_additivity():
    df = synthetic_pairs()
    df.loc[::7, "x2"] = np.nan                         # exercise missing indicators
    b = models.fit_final_model(df, ["x1", "x2"], "y")
    row = df.iloc[3][["x1", "x2"]].to_dict()
    base, contrib = linear_contributions(b, row)
    p = b["pipeline"].predict_proba(pd.DataFrame([row]))[0, 1]
    assert abs(base + contrib["contribution"].sum() - np.log(p / (1 - p))) < 1e-8


# ------------------------------------------------------------ audit & sampling

def test_doubly_disjoint_split():
    df = pd.DataFrame({"r": ["a", "a", "b", "c", "d", "e"], "j": ["x", "y", "y", "z", "w", "w"]})
    tr, te, info = data_audit.doubly_disjoint_split(df, "r", "j", test_size=0.3)
    assert not set(df.loc[tr, "r"]) & set(df.loc[te, "r"])
    assert not set(df.loc[tr, "j"]) & set(df.loc[te, "j"])
    audit = data_audit.audit_pairs(df, "r", "j")
    assert audit["n_unique_resumes"] == 5


def test_pooled_sampling_uses_each_resume_once():
    jds = pd.DataFrame({"jd_id": ["J1", "J2"], "jd_text": [JD, "Backend Java developer with Spring Boot"]})
    resumes = pd.DataFrame({"resume_id": [f"R{i}" for i in range(8)],
                            "resume_text": [RESUME] * 3 + ["Java Spring Boot developer"] * 5})
    pairs = pooled_pairs(jds, resumes, per_jd=4)
    assert pairs.resume_id.is_unique and len(pairs) == 8
    sheets = annotation_sheets(pairs, jds, resumes)
    for k, s in sheets.items():
        if k.startswith("pair_sheet"):
            assert "source" not in s.columns                     # annotators blind to sampling source
            assert not any("@example.com" in t for t in s.resume_text)   # PII masked
            assert "relevance_grade_0_1_2" in s.columns
