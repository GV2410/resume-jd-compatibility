"""Feature engineering and compatibility scoring (pipeline stages: Feature
Engineering and Compatibility Scoring).

Feature groups follow the research design:
    A skill, B similarity, C experience, D education, E keyword,
    F resume quality, G optional (certifications, projects).
Missing information is represented as NaN, never as 0, because "the JD does not
state an experience requirement" is different from "the candidate has zero
years". Models impute and add missing-indicators explicitly.
"""
from __future__ import annotations

import re
from collections import Counter

import numpy as np

from . import config
from .preprocessing import lexical_normalize, section_completeness, split_sentences

NaN = float("nan")

ACTION_VERBS = {
    "achieved", "analyzed", "analysed", "architected", "automated", "built", "collaborated",
    "conducted", "created", "delivered", "deployed", "designed", "developed", "drove", "enhanced",
    "established", "evaluated", "executed", "streamlined", "generated", "identified", "implemented",
    "improved", "increased", "launched", "led", "managed", "mentored", "migrated", "modeled",
    "modelled", "monitored", "negotiated", "optimized", "optimised", "organized", "organised",
    "oversaw", "performed", "planned", "prepared", "presented", "processed", "produced", "reduced",
    "researched", "resolved", "reviewed", "scaled", "spearheaded", "supervised", "supported",
    "tested", "trained", "transformed", "visualized", "wrote", "maintained", "coordinated",
    "engineered", "integrated", "forecasted", "cleaned", "extracted", "authored", "facilitated",
}
_STOP = {"the", "and", "for", "with", "you", "our", "are", "will", "your", "this", "that", "have",
         "from", "work", "team", "who", "all", "can", "able", "their", "they", "job", "role",
         "experience", "years", "strong", "skills", "knowledge", "working", "including", "etc"}


def _check_no_protected(features: dict) -> None:
    """Fail loudly if a protected or proxy attribute sneaks into the features."""
    for name in features:
        tokens = set(name.lower().split("_"))
        for term in config.PROTECTED_OR_PROXY_TERMS:
            if ("_" in term and term in name.lower()) or term in tokens:
                raise ValueError(f"Feature '{name}' matches protected/proxy term '{term}'")


def _coverage(jd_skills: set[str], resume_skills: set[str]) -> float:
    return len(jd_skills & resume_skills) / len(jd_skills) if jd_skills else NaN


def _quantified_sentences(sentences: list[str]) -> int:
    """Sentences with a number that is not just a year or a date."""
    count = 0
    for s in sentences:
        cleaned = re.sub(r"\b(?:0?[1-9]|1[0-2])\s*[/.\-]\s*(?:19|20)\d{2}\b", " ", s)
        cleaned = re.sub(r"\b(?:19[7-9]\d|20[0-4]\d)\b", " ", cleaned)
        if re.search(r"\d|\bpercent\b", cleaned):
            count += 1
    return count


def jd_keywords(jd_text: str, tfidf=None, k: int = 15) -> list[str]:
    """Important JD terms: TF-IDF top terms if a fitted matcher is available,
    otherwise the most frequent non-stopword terms (documented fallback)."""
    if tfidf is not None and getattr(tfidf, "vectorizer", None) is not None:
        terms = tfidf.top_jd_terms(jd_text, k)
        if terms:
            return terms
    tokens = [t for t in lexical_normalize(jd_text).split() if len(t) > 2 and t not in _STOP and not t.isdigit()]
    return [t for t, _ in Counter(tokens).most_common(k)]


def build_features(resume, jd, tfidf_sim: float, doc_sims: dict[str, float],
                   req_aggregates: dict[str, float], keywords: list[str]) -> dict[str, float]:
    """Build the feature vector for one resume–JD pair.

    Purpose: the single, documented feature definition used in statistics,
        models and the app.
    Inputs: ResumeProfile, JDProfile, TF-IDF similarity, whole-document SBERT
        similarities, requirement-level aggregates, JD keywords.
    Outputs: dict feature_name -> float (NaN where undefined).
    Assumptions: skill importance comes from jd_parser; categories technical
        and tool are pooled as "technical".
    """
    r_skills = set(resume.skills.skills)
    jd_imp = jd.skill_importance
    jd_all = set(jd_imp)
    jd_req = {s for s, i in jd_imp.items() if i == "required"}
    jd_pref = {s for s, i in jd_imp.items() if i == "preferred"}
    cats = jd.skill_categories
    jd_tech = {s for s in jd_all if cats.get(s) in {"technical", "tool"}}
    jd_soft = {s for s in jd_all if cats.get(s) == "soft"}
    jd_domain = {s for s in jd_all if cats.get(s) == "domain"}
    evidenced = {s for s in r_skills if resume.skills.evidence.get(s)}

    f: dict[str, float] = {
        # A. skills
        "jd_n_skills": float(len(jd_all)),
        "n_matched_skills": float(len(jd_all & r_skills)),
        "n_missing_skills": float(len(jd_all - r_skills)),
        "skill_coverage": _coverage(jd_all, r_skills),
        "required_skill_coverage": _coverage(jd_req, r_skills),
        "preferred_skill_coverage": _coverage(jd_pref, r_skills),
        "technical_skill_coverage": _coverage(jd_tech, r_skills),
        "soft_skill_coverage": _coverage(jd_soft, r_skills),
        "domain_skill_coverage": _coverage(jd_domain, r_skills),
        "evidenced_skill_coverage": _coverage(jd_all, evidenced),
        # B. similarity
        "tfidf_sim": tfidf_sim,
        **doc_sims,
        **req_aggregates,
    }

    # C. experience
    req_y, cand_y = jd.min_years, resume.experience.years
    f["exp_requirement_stated"] = 1.0 if req_y is not None else 0.0
    f["jd_min_years"] = req_y if req_y is not None else NaN
    f["cand_years"] = cand_y if cand_y is not None else NaN
    if req_y is not None and cand_y is not None:
        f["exp_gap_years"] = cand_y - req_y
        f["exp_meets"] = 1.0 if cand_y >= req_y else 0.0
        f["exp_ratio_capped"] = min(cand_y / req_y, 1.0) if req_y > 0 else 1.0
    else:
        f["exp_gap_years"] = f["exp_meets"] = f["exp_ratio_capped"] = NaN

    # D. education
    f["jd_degree_level"] = float(jd.degree_level) if jd.degree_level else NaN
    f["cand_degree_level"] = float(resume.degree_level)
    if jd.degree_level:
        f["edu_meets"] = 1.0 if resume.degree_level >= jd.degree_level else 0.0
        f["edu_level_gap"] = float(resume.degree_level - jd.degree_level)
    else:
        f["edu_meets"] = f["edu_level_gap"] = NaN
    f["edu_flexible"] = 1.0 if jd.degree_flexible else 0.0

    # E. keywords
    r_tokens = lexical_normalize(resume.text).split()
    r_counts = Counter(r_tokens)
    r_lex = " " + " ".join(r_tokens) + " "
    present = [k for k in keywords if f" {k} " in r_lex]
    hits = sum(r_counts[k] if " " not in k else r_lex.count(f" {k} ") for k in keywords)
    f["important_keyword_coverage"] = len(present) / len(keywords) if keywords else NaN
    f["keyword_frequency"] = float(hits)
    f["keyword_density"] = 100.0 * hits / len(r_tokens) if r_tokens else NaN

    # F. resume quality
    evidence_secs = [v for k, v in resume.sections.items() if k in {"experience", "projects", "achievements"}]
    ev_sents = split_sentences("\n".join(evidence_secs), min_words=3) if evidence_secs else resume.sentences
    f["section_completeness"] = section_completeness(resume.sections)
    f["n_sections"] = float(len([k for k in resume.sections if k != "header"]))
    f["n_quantified_achievements"] = float(_quantified_sentences(ev_sents))
    starts = [s.split()[0].lower().strip(",.;:") for s in ev_sents if s.split()]
    f["action_verb_rate"] = sum(w in ACTION_VERBS for w in starts) / len(starts) if starts else NaN
    f["resume_word_count"] = float(len(r_tokens))
    f["skill_diversity"] = float(len(r_skills))
    f["n_skill_categories"] = float(len(set(resume.skills.skills.values())))
    f["listed_only_skill_share"] = (len(resume.skills.listed_only()) / len(r_skills)) if r_skills else NaN

    # G. optional
    certs = resume.sections.get("certifications", "")
    f["n_certifications"] = float(len([l for l in certs.split("\n") if len(l.split()) >= 2])) if certs else \
        float(len(re.findall(r"\bcertifi(?:ed|cation)\b", resume.text, re.I)))
    projects = resume.sections.get("projects", "")
    f["n_project_lines"] = float(len([l for l in projects.split("\n") if len(l.split()) >= 3]))

    _check_no_protected(f)
    return f


# ------------------------------------------------------------ component scores

def component_scores(f: dict[str, float]) -> dict[str, float | None]:
    """Interpretable 0–100 components for the dashboard (None = not applicable).

    skill       share of JD skills found in the resume
    semantic    share of JD requirements whose best resume evidence reaches the
                (provisional, to-be-calibrated) similarity threshold
    experience  candidate years / required years, capped at 100
    education   100 if the stated degree level is met, else 0
    keyword     share of important JD terms that appear in the resume
    """
    def pct(x):
        return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(100 * float(x), 1)

    return {
        "skill": pct(f.get("skill_coverage")),
        "semantic": pct(f.get("req_share_above_threshold")),
        "experience": pct(f.get("exp_ratio_capped")),
        "education": pct(f.get("edu_meets")),
        "keyword": pct(f.get("important_keyword_coverage")),
    }


def combine_components(components: dict[str, float | None], scheme: str = "equal",
                       weights: dict[str, float] | None = None) -> float | None:
    """Combine available components into one indicator (0–100).

    scheme "equal": mean of available components.
    scheme "expert": pre-specified config.EXPERT_COMPONENT_WEIGHTS, renormalised
        over available components.
    scheme "custom": caller-supplied weights (e.g. learned in-fold by LR).
    Components that are None (e.g. JD states no experience) are excluded and
    the weights renormalised, so missing information neither helps nor hurts.
    """
    avail = {k: v for k, v in components.items() if v is not None}
    if not avail:
        return None
    if scheme == "equal":
        return round(float(np.mean(list(avail.values()))), 1)
    w = config.EXPERT_COMPONENT_WEIGHTS if scheme == "expert" else (weights or {})
    tot = sum(w.get(k, 0.0) for k in avail)
    if tot == 0:
        return None
    return round(sum(w.get(k, 0.0) * v for k, v in avail.items()) / tot, 1)
