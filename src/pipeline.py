"""End-to-end orchestration.

`analyze()` runs one resume against one JD and returns everything the app's
seven screens need. `batch_features()` runs the identical code over an
annotated pair table for the research experiments, so the paper's numbers and
the MVP's numbers come from the same functions.
"""
from __future__ import annotations

import copy
import logging
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from . import config
from .explainability import linear_contributions, plain_language
from .feature_engineering import build_features, combine_components, component_scores, jd_keywords
from .jd_parser import JDProfile, parse_jd
from .models import load_bundle
from .profiles import ResumeProfile, build_resume_profile
from .recommendations import (build_roadmap, gaps_as_dicts, interview_topics, requirement_status,
                              skill_gap_report)
from .semantic_matcher import (LexicalFallbackEncoder, aggregate_requirement_similarity,
                               requirement_level_matching, whole_document_similarity)
from .skill_normalization import canonical_categories, canonicalize
from .tfidf_matcher import TfidfMatcher

log = logging.getLogger(__name__)
TFIDF_PATH = config.MODELS_DIR / "tfidf_background.joblib"
MODEL_PATH = config.MODELS_DIR / "relevance_lr_bundle.joblib"


def load_resources(try_sbert: bool = True) -> dict:
    """Load the encoder, TF-IDF matcher and trained model if available.

    Falls back gracefully and records why, so the app can say exactly which
    parts of the analysis are running.
    """
    notes = []
    encoder, semantic_mode = None, "none"
    if try_sbert:
        # 1) verified local ONNX export (fast, no PyTorch); 2) sentence-transformers download
        try:
            from .semantic_matcher import OnnxMiniLMEncoder
            encoder, semantic_mode = OnnxMiniLMEncoder(), "sbert"
        except Exception:
            try:
                from .semantic_matcher import SbertEncoder
                encoder, semantic_mode = SbertEncoder(), "sbert"
            except Exception as exc:  # no internet, no torch, etc.
                notes.append(f"Semantic model unavailable ({type(exc).__name__}); "
                             "run scripts/fetch_minilm.py. Using lexical evidence matching.")
    if encoder is None:
        encoder, semantic_mode = LexicalFallbackEncoder(), "lexical_fallback"
    if TFIDF_PATH.exists():
        tfidf = TfidfMatcher.load(TFIDF_PATH)
    else:
        tfidf = TfidfMatcher()
        notes.append("No background TF-IDF model found; word overlap uses term frequency without IDF.")
    bundle = load_bundle(MODEL_PATH)
    if bundle is not None and not bundle.get("validated_for_deployment", False):
        notes.append("A trained model was found but it has not passed held-out validation, so it is not used.")
        bundle = None
    if bundle is None:
        notes.append("No trained relevance model yet; the overall indicator is a provisional equal-weight average.")
    return {"encoder": encoder, "semantic_mode": semantic_mode, "tfidf": tfidf, "bundle": bundle, "notes": notes}


# ------------------------------------------------------------ user corrections

def apply_resume_overrides(profile: ResumeProfile, overrides: dict | None) -> ResumeProfile:
    """Apply user corrections from screen 1 (skills list, years, degree level).

    Skills a user adds that are not found in the text are kept with no
    evidence, so the gap engine still reports them as 'listed only'.
    """
    if not overrides:
        return profile
    p = copy.deepcopy(profile)
    if "skills" in overrides:
        cats = canonical_categories()
        wanted = {canonicalize(s) or s.strip() for s in overrides["skills"] if s and s.strip()}
        p.skills.skills = {s: cats.get(s, p.skills.skills.get(s, "technical")) for s in wanted}
        p.skills.evidence = {s: p.skills.evidence.get(s, []) for s in wanted}
    if overrides.get("cand_years") is not None:
        p.experience.years, p.experience.method = float(overrides["cand_years"]), "user_corrected"
    if overrides.get("degree_level") is not None:
        p.degree_level = int(overrides["degree_level"])
    return p


def apply_jd_overrides(jd: JDProfile, overrides: dict | None) -> JDProfile:
    """Apply user corrections from screen 2 (years, degree level, skill importance)."""
    if not overrides:
        return jd
    j = copy.deepcopy(jd)
    if "min_years" in overrides:
        j.min_years = overrides["min_years"]
    if overrides.get("degree_level") is not None:
        j.degree_level = int(overrides["degree_level"])
    if "skill_importance" in overrides:
        cats = canonical_categories()
        j.skill_importance = dict(overrides["skill_importance"])
        j.skill_categories = {s: j.skill_categories.get(s, cats.get(s, "technical")) for s in j.skill_importance}
    return j


# ------------------------------------------------------------ single pair

SEMANTIC_FEATURES = ("sbert_doc_trunc", "sbert_doc_chunked", "req_sim_mean", "req_sim_min", "req_sim_max",
                     "req_sim_weighted", "req_sim_required_mean", "req_sim_preferred_mean",
                     "resp_sim_mean", "req_share_above_threshold")


def compute_features(resume: ResumeProfile, jd: JDProfile, jd_text: str, encoder, tfidf: TfidfMatcher,
                     semantic_mode: str = "sbert"):
    """Features plus the requirement matches needed for evidence display.

    When semantic_mode is not "sbert", semantic features are set to NaN: the
    fallback encoder's cosine scale is not comparable with SBERT's, so its
    values must not be used as semantic features or thresholded.
    """
    tfidf_sim = tfidf.similarity(resume.text, jd_text)
    doc_sims = whole_document_similarity(resume.text, jd_text, encoder)
    matches, _ = requirement_level_matching(jd.requirements, resume.sentences, encoder)
    req_agg = aggregate_requirement_similarity(matches)
    feats = build_features(resume, jd, tfidf_sim, doc_sims, req_agg, jd_keywords(jd_text, tfidf))
    if semantic_mode != "sbert":
        for k in SEMANTIC_FEATURES:
            feats[k] = float("nan")
    return feats, matches


def analyze(resume_text: str, jd_text: str, resources: dict,
            resume_overrides: dict | None = None, jd_overrides: dict | None = None,
            resume_profile: ResumeProfile | None = None, jd_profile: JDProfile | None = None) -> dict:
    """Analyse one resume against one JD.

    Purpose: the single entry point used by the Streamlit app.
    Inputs: raw texts; resources from load_resources(); optional user
        corrections; optional pre-built profiles.
    Outputs: dict with features, components, overall indicator (and how it was
        computed), requirement evidence, skill gaps, roadmap, interview topics,
        model explanation (if a compatible trained model exists) and warnings.
    Assumptions: the overall indicator is a compatibility indicator for this
        JD, not a probability of being shortlisted or hired.
    """
    resume = apply_resume_overrides(resume_profile or build_resume_profile(resume_text), resume_overrides)
    jd = apply_jd_overrides(jd_profile or parse_jd(jd_text), jd_overrides)
    encoder, tfidf, bundle = resources["encoder"], resources["tfidf"], resources["bundle"]
    semantic_mode = resources["semantic_mode"]

    feats, matches = compute_features(resume, jd, jd_text, encoder, tfidf, semantic_mode)
    components = component_scores(feats)
    semantic_ok = semantic_mode == "sbert"
    warnings = list(resume.warnings) + list(resources.get("notes", []))

    explanation, overall, overall_method = None, None, "equal_weight_provisional"
    if bundle is not None and bundle.get("semantic_encoder") == getattr(encoder, "name", None):
        prob = float(bundle["pipeline"].predict_proba(
            pd.DataFrame([{f: feats.get(f, np.nan) for f in bundle["features"]}]))[0, 1])
        overall, overall_method = round(100 * prob, 1), "model"
        base, contribs = linear_contributions(bundle, feats)
        explanation = {"base_log_odds": base, "contributions": contribs.to_dict("records"),
                       "plain": plain_language(contribs)}
    else:
        if bundle is not None:
            warnings.append("The trained model was built with a different encoder, so it was not applied.")
        overall = combine_components(components, "equal")

    # Semantic "related evidence" rules only apply when a real semantic model ran.
    gaps = skill_gap_report(resume, jd, matches if semantic_ok else [])
    req_rows = [{**asdict(m), "status": requirement_status(m.similarity) if semantic_ok else "Not assessed"}
                for m in matches]
    return {
        "resume_profile": resume, "jd_profile": jd,
        "features": feats, "components": components,
        "overall": overall, "overall_method": overall_method,
        "semantic_mode": semantic_mode, "tfidf_mode": tfidf.mode,
        "requirement_matches": req_rows,
        "skill_gaps": gaps_as_dicts(gaps),
        "listed_only_skills": resume.skills.listed_only(),
        "roadmap": build_roadmap(gaps, feats, jd, resume),
        "interview_topics": interview_topics(jd, gaps),
        "explanation": explanation,
        "warnings": warnings,
    }


# ------------------------------------------------------------ batch (research)

def batch_features(pairs: pd.DataFrame, resume_col: str, jd_col: str, encoder, tfidf: TfidfMatcher,
                   resume_id_col: str | None = None, jd_id_col: str | None = None,
                   allow_fallback: bool = False, test_stand_in: bool = False,
                   reference_date=None) -> pd.DataFrame:
    """Compute features for every row of an annotated pair table.

    Purpose: produce data/processed/pair_features.csv for Phases 10–13.
    Inputs: pairs dataframe with resume and JD text columns (and optional ids
        so each document is parsed once); encoder; TF-IDF matcher fitted on
        TRAINING documents only (see scripts/run_experiments.py);
        reference_date: collection date of the resumes, used for "Present".
    Outputs: dataframe aligned to `pairs` with all features and comp_* columns.
    `test_stand_in` (tests only) keeps fallback-encoder values in the semantic
    columns so downstream code paths can be exercised; never use for results.
    """
    if isinstance(encoder, LexicalFallbackEncoder) and not allow_fallback:
        raise ValueError("batch_features needs the real SBERT encoder; the lexical fallback is for tests only.")
    semantic_mode = "lexical_fallback" if isinstance(encoder, LexicalFallbackEncoder) else "sbert"
    if test_stand_in:
        if not allow_fallback:
            raise ValueError("test_stand_in requires allow_fallback=True")
        semantic_mode = "sbert"   # TEST ONLY: lets code paths run; outputs are not results
    r_cache: dict = {}
    j_cache: dict = {}
    rows = []
    for _, row in pairs.iterrows():
        rk = row[resume_id_col] if resume_id_col else row[resume_col]
        jk = row[jd_id_col] if jd_id_col else row[jd_col]
        if rk not in r_cache:
            r_cache[rk] = build_resume_profile(row[resume_col], reference_date=reference_date)
        if jk not in j_cache:
            j_cache[jk] = parse_jd(row[jd_col])
        feats, _ = compute_features(r_cache[rk], j_cache[jk], row[jd_col], encoder, tfidf, semantic_mode)
        comps = component_scores(feats)
        rows.append({**feats, **{f"comp_{k}": (np.nan if v is None else v) for k, v in comps.items()}})
    return pd.DataFrame(rows, index=pairs.index)
