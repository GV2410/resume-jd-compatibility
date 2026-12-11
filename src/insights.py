"""Structured summaries for the analysis screens.

Each function turns the objects produced by `pipeline`/`profiles`/`jd_parser`
into plain dictionaries and dataframes that a view can render without doing any
analysis of its own. Nothing here invents information: where a value cannot be
determined it is returned as None and the interface says so.
"""
from __future__ import annotations

import re
from collections import Counter

import pandas as pd

from .feature_engineering import ACTION_VERBS, _quantified_sentences, jd_keywords
from .preprocessing import lexical_normalize, split_sentences
from .skill_normalization import canonical_categories

CATEGORY_LABEL = {"technical": "Technical", "tool": "Tools and platforms",
                  "domain": "Domain", "soft": "Soft skills"}
SECTION_LABEL = {"summary": "Summary", "skills": "Skills", "experience": "Experience",
                 "education": "Education", "projects": "Projects",
                 "certifications": "Certifications", "achievements": "Achievements",
                 "publications": "Publications", "languages": "Languages",
                 "interests": "Interests", "header": "Header"}
CORE_SECTIONS = ("experience", "education", "skills")


# ---------------------------------------------------------------- resume

def resume_overview(profile) -> dict:
    """Headline facts extracted from a CV, with None where nothing was found."""
    sections = profile.sections
    certs = [l for l in sections.get("certifications", "").split("\n") if len(l.split()) >= 2]
    projects = [l for l in sections.get("projects", "").split("\n") if len(l.split()) >= 3]
    return {
        "years_experience": profile.experience.years,
        "experience_method": profile.experience.method,
        "stated_years": profile.experience.stated_years,
        "degree_level": profile.degree_level,
        "n_skills": len(profile.skills.skills),
        "n_evidenced": sum(1 for s in profile.skills.skills if profile.skills.evidence.get(s)),
        "n_listed_only": len(profile.skills.listed_only()),
        "sections_found": [SECTION_LABEL.get(s, s.title()) for s in sections if s != "header"],
        "missing_core_sections": [SECTION_LABEL[s] for s in CORE_SECTIONS if s not in sections],
        "certifications": certs,
        "projects": projects,
        "word_count": len(lexical_normalize(profile.text).split()),
        "warnings": profile.warnings,
    }


def skill_distribution(profile) -> pd.DataFrame:
    """Skills grouped by category, with whether each is backed by a described line."""
    rows = []
    for skill, category in sorted(profile.skills.skills.items()):
        evidence = profile.skills.evidence.get(skill) or []
        rows.append({"Skill": skill, "Category": CATEGORY_LABEL.get(category, category.title()),
                     "Evidenced": "Yes" if evidence else "Listed only",
                     "Where": evidence[0][:130] + ("…" if evidence and len(evidence[0]) > 130 else "")
                              if evidence else ""})
    return pd.DataFrame(rows)


def resume_strengths(profile) -> dict:
    """Signals a reader can act on: quantified results, action verbs, evidence coverage."""
    evidence_text = "\n".join(v for k, v in profile.sections.items()
                              if k in {"experience", "projects", "achievements"})
    units = split_sentences(evidence_text, min_words=3) or profile.sentences
    starts = [s.split()[0].lower().strip(",.;:") for s in units if s.split()]
    n_skills = len(profile.skills.skills) or 1
    strengths, gaps = [], []
    quantified = _quantified_sentences(units)
    (strengths if quantified >= 3 else gaps).append(
        f"{quantified} of {len(units)} experience or project lines include a measurable result")
    verb_rate = sum(w in ACTION_VERBS for w in starts) / len(starts) if starts else 0
    (strengths if verb_rate >= 0.4 else gaps).append(
        f"{verb_rate:.0%} of those lines open with an action verb")
    evidenced = sum(1 for s in profile.skills.skills if profile.skills.evidence.get(s))
    (strengths if evidenced / n_skills >= 0.6 else gaps).append(
        f"{evidenced} of {len(profile.skills.skills)} skills are backed by a described piece of work")
    for section in CORE_SECTIONS:
        if section not in profile.sections:
            gaps.append(f"No {SECTION_LABEL[section].lower()} heading was recognised")
    if profile.experience.years is None:
        gaps.append("Total experience could not be read from your dates")
    return {"strengths": strengths, "gaps": gaps, "quantified": quantified,
            "action_verb_rate": verb_rate, "n_units": len(units)}


def frequent_terms(text: str, k: int = 15) -> pd.DataFrame:
    """Most frequent meaningful terms, for the keyword view."""
    stop = {"the", "and", "for", "with", "you", "our", "are", "will", "your", "this", "that",
            "have", "from", "work", "team", "who", "all", "can", "able", "their", "they", "job",
            "role", "using", "used", "including", "etc", "also", "was", "were"}
    tokens = [t for t in lexical_normalize(text).split()
              if len(t) > 2 and t not in stop and not t.isdigit()]
    return pd.DataFrame(Counter(tokens).most_common(k), columns=["Term", "Count"])


# ---------------------------------------------------------------- job description

def jd_overview(jd) -> dict:
    units = jd.units
    kinds = Counter(u.kind for u in units)
    return {
        "title": jd.title,
        "min_years": jd.min_years,
        "degree_level": jd.degree_level,
        "degree_flexible": jd.degree_flexible,
        "n_units": len(units),
        "n_requirements": kinds.get("requirement", 0),
        "n_responsibilities": kinds.get("responsibility", 0),
        "n_boilerplate": kinds.get("boilerplate", 0),
        "n_unclassified": kinds.get("other", 0),
        "required_skills": [s for s, i in jd.skill_importance.items() if i == "required"],
        "preferred_skills": [s for s, i in jd.skill_importance.items() if i == "preferred"],
        "other_skills": [s for s, i in jd.skill_importance.items() if i == "unspecified"],
        "responsibilities": [u.text for u in units if u.kind == "responsibility"],
        "requirements": [u.text for u in units if u.kind == "requirement"],
    }


def jd_skill_table(jd) -> pd.DataFrame:
    cats = canonical_categories()
    rows = [{"Skill": s, "Importance": i.title(),
             "Category": CATEGORY_LABEL.get(jd.skill_categories.get(s, cats.get(s, "technical")),
                                            "Technical")}
            for s, i in jd.skill_importance.items()]
    order = {"Required": 0, "Preferred": 1, "Unspecified": 2}
    return pd.DataFrame(rows).sort_values(["Importance", "Skill"],
                                          key=lambda c: c.map(order) if c.name == "Importance" else c)


def jd_parse_quality(jd) -> dict:
    """How confidently the posting was segmented — shown so users can judge the rest."""
    total = len(jd.units) or 1
    unclassified = sum(1 for u in jd.units if u.kind == "other") / total
    level = "good" if unclassified < 0.35 else ("partial" if unclassified < 0.6 else "poor")
    message = {
        "good": "The posting was segmented cleanly.",
        "partial": "Some lines could not be classified, usually because headings are missing. "
                   "Check the requirement list and correct anything wrong.",
        "poor": "Most lines could not be classified. Postings stored as one long paragraph, with no "
                "headings, are read poorly — paste a version with its original line breaks if you can.",
    }[level]
    return {"unclassified_share": unclassified, "level": level, "message": message}


# ---------------------------------------------------------------- match

def match_table(result: dict) -> pd.DataFrame:
    """One row per skill named in either document: where it appears and the verdict."""
    resume = result["resume_profile"].skills
    jd = result["jd_profile"]
    rows = []
    for gap in result["skill_gaps"]:
        rows.append({"Skill": gap["skill"], "In resume": "Yes" if gap["skill"] in resume.skills else "No",
                     "In job description": "Yes", "Importance": gap["importance"].title(),
                     "Status": {"Matched": "Matched", "Partial": "Partial", "Missing": "Missing"}[gap["status"]],
                     "Note": gap["reason"]})
    extra = sorted(set(resume.skills) - set(jd.skill_importance))
    for skill in extra:
        rows.append({"Skill": skill, "In resume": "Yes", "In job description": "No",
                     "Importance": "—", "Status": "Additional",
                     "Note": "In your resume but not named in this posting."})
    order = {"Missing": 0, "Partial": 1, "Matched": 2, "Additional": 3}
    imp = {"Required": 0, "Preferred": 1, "Unspecified": 2, "—": 3}
    df = pd.DataFrame(rows)
    return df.sort_values(["Status", "Importance", "Skill"],
                          key=lambda c: c.map(order) if c.name == "Status"
                          else (c.map(imp) if c.name == "Importance" else c)).reset_index(drop=True)


def match_counts(result: dict) -> dict:
    statuses = Counter(g["status"] for g in result["skill_gaps"])
    resume_skills = set(result["resume_profile"].skills.skills)
    jd_skills = set(result["jd_profile"].skill_importance)
    return {"matched": statuses.get("Matched", 0), "partial": statuses.get("Partial", 0),
            "missing": statuses.get("Missing", 0),
            "additional": len(resume_skills - jd_skills),
            "required": sum(1 for i in result["jd_profile"].skill_importance.values() if i == "required"),
            "jd_total": len(jd_skills), "resume_total": len(resume_skills)}


def category_breakdown(result: dict) -> pd.DataFrame:
    """Match rate per skill category — only categories the posting actually names."""
    jd = result["jd_profile"]
    cats = canonical_categories()
    rows = {}
    status = {g["skill"]: g["status"] for g in result["skill_gaps"]}
    for skill in jd.skill_importance:
        label = CATEGORY_LABEL.get(jd.skill_categories.get(skill, cats.get(skill, "technical")), "Technical")
        entry = rows.setdefault(label, {"Category": label, "Required by posting": 0, "Matched": 0})
        entry["Required by posting"] += 1
        entry["Matched"] += status.get(skill) == "Matched"
    df = pd.DataFrame(rows.values())
    if not df.empty:
        df["Match rate"] = (df["Matched"] / df["Required by posting"]).round(2)
    return df.sort_values("Required by posting", ascending=False) if not df.empty else df


def keyword_alignment(result: dict, jd_text: str, tfidf=None, k: int = 14) -> pd.DataFrame:
    """The posting's distinctive terms, and whether each appears in the resume."""
    terms = jd_keywords(jd_text, tfidf, k)
    resume_tokens = " " + " ".join(lexical_normalize(result["resume_profile"].text).split()) + " "
    rows = [{"Term": t, "In resume": "Yes" if f" {t} " in resume_tokens else "No",
             "Times in resume": resume_tokens.count(f" {t} ")} for t in terms]
    return pd.DataFrame(rows).sort_values(["In resume", "Term"])


def experience_alignment(result: dict) -> dict:
    f = result["features"]
    jd, profile = result["jd_profile"], result["resume_profile"]
    required, candidate = jd.min_years, profile.experience.years
    if required is None:
        verdict = "The posting does not state a minimum."
    elif candidate is None:
        verdict = "Your total experience could not be read from your dates — correct it to compare."
    elif candidate >= required:
        verdict = f"Meets the stated minimum ({candidate:g} years against {required:g})."
    else:
        verdict = (f"Below the stated minimum by {required - candidate:g} years "
                   f"({candidate:g} against {required:g}).")
    return {"required": required, "candidate": candidate, "verdict": verdict,
            "method": profile.experience.method, "ratio": f.get("exp_ratio_capped")}


def education_alignment(result: dict) -> dict:
    from .info_extraction import DEGREE_LEVELS
    jd, profile = result["jd_profile"], result["resume_profile"]
    if not jd.degree_level:
        verdict = "The posting does not state a degree requirement."
    elif profile.degree_level >= jd.degree_level:
        verdict = f"Meets the stated requirement ({DEGREE_LEVELS[profile.degree_level]})."
    else:
        verdict = (f"The posting asks for {DEGREE_LEVELS[jd.degree_level]}; "
                   f"{DEGREE_LEVELS[profile.degree_level]} was found in your resume."
                   + (" It also accepts equivalent experience." if jd.degree_flexible else ""))
    return {"required": jd.degree_level, "candidate": profile.degree_level,
            "flexible": jd.degree_flexible, "verdict": verdict}
