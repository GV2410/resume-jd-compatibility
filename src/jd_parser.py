"""Job-description parsing (pipeline stages: Job Description Parsing and
JD Requirement Extraction).

Each JD is split into units, and each unit is labelled with
    kind:       requirement | responsibility | boilerplate | other
    importance: required | preferred | unspecified
using section context first and sentence-level cue words second. The labels are
rule-based so their accuracy can be measured against the gold set (RQ1).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from . import config
from .info_extraction import extract_required_years, required_degree_level
from .preprocessing import normalize_text, split_sentences
from .skill_extraction import find_skills

_HEADERS = {
    ("requirement", "preferred"): [
        "preferred qualifications", "preferred skills", "desired skills", "nice to have",
        "nice-to-have", "good to have", "bonus points", "pluses", "preferred", "bonus",
    ],
    ("requirement", "required"): [
        "minimum qualifications", "basic qualifications", "required qualifications", "required skills",
        "key requirements", "requirements", "must have", "must-haves", "must haves", "qualifications",
        "what you need", "what you'll need", "what we're looking for", "what we are looking for",
        "who you are", "your profile", "skills required", "you have", "eligibility", "skills",
    ],
    ("responsibility", "unspecified"): [
        "key responsibilities", "job responsibilities", "responsibilities", "what you'll do",
        "what you will do", "duties", "your role", "the role", "role overview", "day to day",
        "job description", "about the role",
    ],
    ("boilerplate", "unspecified"): [
        "about us", "about the company", "who we are", "benefits", "perks", "what we offer",
        "why join us", "compensation", "salary", "equal opportunity", "our values", "we offer",
        "company overview", "how to apply",
    ],
}
_HEADER_LIST = sorted(((h, k) for k, hs in _HEADERS.items() for h in hs), key=lambda x: -len(x[0]))

_PREFERRED_CUES = re.compile(
    r"\b(nice to have|nice-to-have|preferred|is a plus|a plus|bonus|ideally|desirable|"
    r"an advantage|advantageous|good to have|would be great|familiarity with)\b", re.I)
_REQUIRED_CUES = re.compile(
    r"\b(must|required|requirement|minimum|at least|mandatory|essential|need to have|"
    r"strong (?:knowledge|experience|proficiency)|proficien\w*)\b", re.I)
_BOILERPLATE_CUES = re.compile(
    r"\b(equal opportunity|we offer|benefits include|401\(k\)|health insurance|paid time off|"
    r"apply now|visa sponsorship|our mission|founded in|award-winning)\b", re.I)


@dataclass
class Requirement:
    """One JD unit that a resume could provide evidence for."""
    req_id: int
    text: str
    kind: str
    importance: str
    skills: list[str] = field(default_factory=list)


@dataclass
class JDProfile:
    title: str | None
    units: list[Requirement]
    skill_importance: dict[str, str]     # canonical skill -> required|preferred|unspecified
    skill_categories: dict[str, str]
    min_years: float | None
    degree_level: int
    degree_flexible: bool

    @property
    def requirements(self) -> list[Requirement]:
        """Units used for requirement-level matching (requirements and responsibilities)."""
        return [u for u in self.units if u.kind in {"requirement", "responsibility"}]


def _match_header(line: str):
    """Return ((kind, importance), remaining_text) if the line is a JD section header."""
    stripped = line.strip().strip("#*_|- ")
    low = stripped.lower()
    for h, key in _HEADER_LIST:
        if low.rstrip(":").strip() == h:
            return key, ""
        if low.startswith(h + ":"):                    # "Requirements: 3+ years of Python"
            return key, stripped[len(h) + 1:].strip()
    return None, ""


_RANK = {"required": 3, "preferred": 2, "unspecified": 1}


def parse_jd(jd_text: str, taxonomy_path=config.SKILLS_FILE) -> JDProfile:
    """Parse a job description into typed, importance-tagged units.

    Purpose: turns free-text JDs into the requirement list that drives skill
        coverage, requirement-level matching and the gap report.
    Inputs: raw JD text.
    Outputs: JDProfile.
    Assumptions:
        - A sentence-level preferred cue overrides a required section context
          ("X is a plus" under "Requirements" is preferred).
        - Units outside any recognised section are kept as requirements with
          unspecified importance only if they mention a skill or a cue word;
          otherwise they are treated as company description ("other").
        - A skill's importance is the strongest importance of any unit that
          mentions it.
    """
    text = normalize_text(jd_text)
    lines = [l for l in text.split("\n") if l.strip()]
    title = lines[0].strip() if lines and len(lines[0].split()) <= 10 else None

    units: list[Requirement] = []
    context = ("other", "unspecified")
    for line in lines:
        header, rest = _match_header(line)
        if header:
            context = header
            if not rest:
                continue
            line = rest
        for sent in split_sentences(line, min_words=2):
            kind, importance = context
            skills = [c for c, *_ in find_skills(sent, taxonomy_path)]
            if _BOILERPLATE_CUES.search(sent):
                kind = "boilerplate"
            if kind == "other" and (skills or _REQUIRED_CUES.search(sent) or _PREFERRED_CUES.search(sent)):
                kind = "requirement"
            if kind in {"requirement", "responsibility"}:
                if _PREFERRED_CUES.search(sent):
                    importance = "preferred"
                elif _REQUIRED_CUES.search(sent):
                    importance = "required"
            units.append(Requirement(len(units), sent, kind, importance, list(dict.fromkeys(skills))))

    skill_importance: dict[str, str] = {}
    skill_categories: dict[str, str] = {}
    for u in units:
        if u.kind not in {"requirement", "responsibility"}:
            continue
        for c, cat, *_ in find_skills(u.text, taxonomy_path):
            skill_categories[c] = cat
            if _RANK[u.importance] > _RANK.get(skill_importance.get(c, ""), 0):
                skill_importance[c] = u.importance

    req_text = "\n".join(u.text for u in units if u.kind in {"requirement", "responsibility"})
    degree_level, flexible = required_degree_level(req_text or text)
    return JDProfile(
        title=title,
        units=units,
        skill_importance=skill_importance,
        skill_categories=skill_categories,
        min_years=extract_required_years(req_text or text),
        degree_level=degree_level,
        degree_flexible=flexible,
    )
