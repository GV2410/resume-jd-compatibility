"""Builds the structured resume profile used by every later stage.

Order matters: PII is masked before anything is stored or embedded, and
sections are detected before experience/education extraction so that dates in
the education section are not counted as work experience.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date

from . import config
from .info_extraction import ExperienceEstimate, candidate_degree_level, estimate_experience_years
from .preprocessing import (detect_sections, mask_pii, normalize_text, repair_fused_headers,
                            split_sentences)
from .skill_extraction import SkillProfile, extract_skill_profile


@dataclass
class ResumeProfile:
    text: str                              # cleaned, PII-masked text
    sections: dict[str, str]
    sentences: list[str]                   # evidence units for requirement matching
    skills: SkillProfile
    experience: ExperienceEstimate
    degree_level: int
    pii_counts: dict[str, int] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


def build_resume_profile(raw_text: str, known_names: list[str] | None = None,
                         reference_date: date | None = None,
                         taxonomy_path=config.SKILLS_FILE) -> ResumeProfile:
    """Turn raw resume text into a ResumeProfile.

    Purpose: one call that performs cleaning -> masking -> sectioning ->
        extraction, used identically by the notebooks and the app.
    Inputs: raw text; optional names to mask; reference date for "Present".
    Outputs: ResumeProfile.
    Assumptions: see the individual extractors. Sentences from the "skills"
        section are excluded from evidence units because a bare list
        ("Python, SQL, Excel") would otherwise match every requirement.
    """
    text = repair_fused_headers(normalize_text(raw_text))
    text, pii_counts = mask_pii(text, known_names)
    sections = detect_sections(text)
    warnings = []
    if len(sections) <= 1:
        warnings.append("No section headings were recognised; results rely on the whole text.")

    evidence_text = "\n".join(v for k, v in sections.items() if k not in {"skills", "interests", "languages"})
    sentences = split_sentences(evidence_text, min_words=3)

    exp_text = sections.get("experience", "")
    if not exp_text:
        exp_text = "\n".join(v for k, v in sections.items() if k != "education")
        warnings.append("No experience section found; experience was estimated from the whole resume.")
    experience = estimate_experience_years(exp_text, sections.get("summary", "") + "\n" + sections.get("header", ""),
                                           reference=reference_date)
    degree_level = candidate_degree_level(sections.get("education", text))

    return ResumeProfile(
        text=text, sections=sections, sentences=sentences,
        skills=extract_skill_profile(sections, taxonomy_path),
        experience=experience, degree_level=degree_level,
        pii_counts=pii_counts, warnings=warnings,
    )
