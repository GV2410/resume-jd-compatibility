"""Skill-gap analysis and recommendations (pipeline stages: Skill Gap Analysis
and Actionable Recommendations).

Truthfulness rule, enforced in the wording of every recommendation: the system
never tells a user to add a skill. It says what evidence is missing and asks the
user to describe genuine experience, or treat the item as a learning gap.

Model explanations (explainability.py) and recommendations are kept separate:
the first describes model behaviour, the second is rule-based advice derived
from the gap report.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np

from . import config

_IMPORTANCE_ORDER = {"required": 0, "preferred": 1, "unspecified": 2}


@dataclass
class SkillGap:
    skill: str
    category: str
    importance: str
    status: str              # Matched | Partial | Missing
    reason: str
    jd_evidence: str | None  # a JD sentence that asks for the skill
    resume_evidence: str | None


def requirement_status(similarity: float,
                       match_thr: float = config.REQ_MATCH_THRESHOLD,
                       partial_thr: float = config.REQ_PARTIAL_THRESHOLD) -> str:
    """Matched / Partial / Missing from a requirement's best-evidence similarity.
    Thresholds are PROVISIONAL until calibrated on requirement-level annotations."""
    if similarity >= match_thr:
        return "Matched"
    if similarity >= partial_thr:
        return "Partial"
    return "Missing"


def skill_gap_report(resume, jd, req_matches, partial_thr: float = config.REQ_PARTIAL_THRESHOLD) -> list[SkillGap]:
    """Classify every JD skill as Matched, Partial or Missing.

    Purpose: the user-facing gap table (screen 4) and input to the roadmap.
    Inputs: ResumeProfile, JDProfile, list of RequirementMatch (may be empty).
    Outputs: list of SkillGap, ordered by importance then status.
    Rules:
        Matched  the skill is named in the resume AND at least one experience,
                 project or summary sentence mentions it.
        Partial  (a) named only in a skills list, with no supporting sentence; or
                 (b) not named, but a JD requirement that mentions it has related
                     resume evidence above the partial threshold (semantic).
        Missing  neither.
    """
    by_req = {m.req_id: m for m in req_matches}
    gaps = []
    for skill, importance in jd.skill_importance.items():
        units = [u for u in jd.requirements if skill in u.skills]
        jd_ev = units[0].text if units else None
        category = jd.skill_categories.get(skill, "technical")
        if skill in resume.skills.skills:
            ev = resume.skills.evidence.get(skill) or []
            if ev:
                gaps.append(SkillGap(skill, category, importance, "Matched",
                                     "Named and supported by a described experience or project.", jd_ev, ev[0]))
            else:
                gaps.append(SkillGap(skill, category, importance, "Partial",
                                     "Listed in your skills, but no experience or project line shows it in use.",
                                     jd_ev, None))
            continue
        related = [by_req[u.req_id] for u in units if u.req_id in by_req]
        related = [m for m in related if m.similarity >= partial_thr and m.best_sentence]
        if related:
            best = max(related, key=lambda m: m.similarity)
            gaps.append(SkillGap(skill, category, importance, "Partial",
                                 "Not named, but a related line in your resume may cover it.",
                                 jd_ev, best.best_sentence))
        else:
            gaps.append(SkillGap(skill, category, importance, "Missing",
                                 "No mention or related evidence found.", jd_ev, None))
    status_order = {"Missing": 0, "Partial": 1, "Matched": 2}
    return sorted(gaps, key=lambda g: (_IMPORTANCE_ORDER[g.importance], status_order[g.status], g.skill))


def build_roadmap(gaps: list[SkillGap], features: dict, jd, resume, max_items: int = 8) -> list[dict]:
    """Prioritised, truthful improvement steps.

    Outputs: list of {"priority": int, "title": str, "detail": str}.
    Priority order: required skills missing > required skills weakly evidenced >
        experience gap > preferred skills > measurable outcomes > structure >
        JD wording.
    """
    items = []
    req_missing = [g for g in gaps if g.importance == "required" and g.status == "Missing"]
    req_partial = [g for g in gaps if g.importance == "required" and g.status == "Partial"]
    pref_missing = [g for g in gaps if g.importance == "preferred" and g.status == "Missing"]

    for g in req_missing:
        items.append({"priority": 1, "title": f"Address the required skill: {g.skill}",
                      "detail": (f"The job description asks for it (\"{g.jd_evidence}\") and your CV shows no evidence of it. "
                                 f"If you have used {g.skill}, add a line saying where and how. "
                                 f"If you have not, treat it as a learning goal rather than adding it to your CV.")})
    for g in req_partial:
        if g.resume_evidence:
            detail = (f"Your line \"{g.resume_evidence}\" may relate to {g.skill}. If that work genuinely "
                      f"involved {g.skill}, name it explicitly and say what you did with it.")
        else:
            detail = (f"You list {g.skill}, but no experience or project line shows you using it. "
                      f"If you have a real example, describe it with the task and the outcome.")
        items.append({"priority": 2, "title": f"Show evidence for {g.skill}", "detail": detail})

    if features.get("exp_meets") == 0.0:
        items.append({"priority": 3, "title": "Experience requirement",
                      "detail": (f"The job description asks for at least {jd.min_years:g} years; the estimate from your dates is "
                                 f"{resume.experience.years:g}. If the estimate is wrong, correct it on the upload "
                                 f"screen. If it is right, highlight projects that show comparable depth — "
                                 f"do not change dates.")})
    if pref_missing:
        names = ", ".join(g.skill for g in pref_missing[:5])
        items.append({"priority": 4, "title": "Preferred skills not evidenced",
                      "detail": (f"The job description lists these as preferred: {names}. Mention any you genuinely have; "
                                 f"the rest are optional learning goals.")})
    n_q = features.get("n_quantified_achievements")
    if n_q is not None and not np.isnan(n_q) and n_q < 2:
        items.append({"priority": 5, "title": "Add measurable outcomes",
                      "detail": ("Few experience or project lines include a measurable result. Where you have real "
                                 "figures (users served, time saved, model accuracy, records processed), add them.")})
    missing_secs = [s for s in ("experience", "education", "skills") if s not in resume.sections]
    if missing_secs:
        items.append({"priority": 6, "title": "Make the structure easy to parse",
                      "detail": (f"No clear heading was found for: {', '.join(missing_secs)}. Standard headings help "
                                 f"both people and parsing software find the information.")})
    kw = features.get("important_keyword_coverage")
    if kw is not None and not np.isnan(kw) and kw < 0.5:
        items.append({"priority": 7, "title": "Use the JD's wording where it is accurate",
                      "detail": ("Less than half of the job description's key terms appear in your CV. Where its phrasing "
                                 "accurately describes work you have done, prefer it over synonyms.")})
    items.sort(key=lambda x: x["priority"])
    return items[:max_items]


def interview_topics(jd, gaps: list[SkillGap], max_items: int = 10) -> list[dict]:
    """Interview preparation topics derived from this JD's own text.

    This replaces the PRD's company-review module: topics come from the JD's
    required skills and responsibilities, not from third-party review data.
    """
    topics = []
    status = {g.skill: g.status for g in gaps}
    for g in gaps:
        if g.importance != "required":
            continue
        if g.category == "soft":
            topics.append({"topic": g.skill, "type": "Behavioural",
                           "prompt": f"Prepare a specific example (situation, action, result) that shows {g.skill.lower()}."})
        elif status[g.skill] == "Matched":
            topics.append({"topic": g.skill, "type": "Technical",
                           "prompt": f"Be ready to walk through a project where you used {g.skill}: choices, trade-offs, results."})
        else:
            topics.append({"topic": g.skill, "type": "Technical (gap)",
                           "prompt": f"Review the fundamentals of {g.skill} and be honest about your current level."})
    for u in [u for u in jd.units if u.kind == "responsibility"][:3]:
        topics.append({"topic": "Responsibility", "type": "Role-specific",
                       "prompt": f"How would you approach: \"{u.text}\"?"})
    return topics[:max_items]


def compare_versions(before: dict, after: dict) -> dict:
    """Before/after comparison for re-evaluation (screen 7).

    Inputs: two AnalysisResult dicts from pipeline.analyze for the same JD.
    Outputs: component deltas, skills whose status changed, and a warning list
        for newly listed skills without supporting evidence (possible keyword
        stuffing).
    Note: an increase shows closer alignment with this JD by our measures only;
        it has not been shown to change hiring outcomes.
    """
    comp_delta = {}
    for k, v in before["components"].items():
        a = after["components"].get(k)
        comp_delta[k] = None if (v is None or a is None) else round(a - v, 1)
    b_status = {g["skill"]: g["status"] for g in before["skill_gaps"]}
    a_status = {g["skill"]: g["status"] for g in after["skill_gaps"]}
    changes = [{"skill": s, "before": b_status[s], "after": a_status.get(s)}
               for s in b_status if a_status.get(s) != b_status[s]]
    new_listed_only = sorted(set(after["listed_only_skills"]) - set(before["listed_only_skills"]))
    warnings = []
    if new_listed_only:
        warnings.append("Newly added skills with no supporting experience or project line: "
                        + ", ".join(new_listed_only) + ". Add them only if you genuinely have them, "
                        "and show where you used them.")
    ov_b, ov_a = before.get("overall"), after.get("overall")
    return {"component_delta": comp_delta, "status_changes": changes,
            "overall_before": ov_b, "overall_after": ov_a,
            "overall_delta": None if ov_b is None or ov_a is None else round(ov_a - ov_b, 1),
            "warnings": warnings}


def gaps_as_dicts(gaps: list[SkillGap]) -> list[dict]:
    return [asdict(g) for g in gaps]
