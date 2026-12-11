"""Skill extraction (pipeline stage: Skill Extraction).

A taxonomy-guided matcher: every alias in the taxonomy is a compiled pattern,
and matches are resolved longest-first without overlaps. Each mention records
the sentence and section it came from, which lets the gap engine distinguish a
skill that is merely listed from one supported by described work.

This deliberately avoids spaCy's stock NER, which has no skill entity type.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

from . import config
from .preprocessing import split_sentences
from .skill_normalization import load_taxonomy

# Sections whose sentences count as *evidence* of using a skill.
EVIDENCE_SECTIONS = {"experience", "projects", "summary", "achievements", "publications", "header"}


@dataclass
class SkillMention:
    canonical: str
    category: str
    matched_text: str
    sentence: str
    section: str


@dataclass
class SkillProfile:
    """All skills found in one document.

    Attributes:
        mentions: every individual match.
        skills: canonical skill -> category.
        evidence: canonical skill -> sentences outside the skills list that
            mention it (empty list = listed only).
    """
    mentions: list[SkillMention] = field(default_factory=list)
    skills: dict[str, str] = field(default_factory=dict)
    evidence: dict[str, list[str]] = field(default_factory=dict)

    def by_category(self) -> dict[str, set[str]]:
        out: dict[str, set[str]] = defaultdict(set)
        for s, c in self.skills.items():
            out[c].add(s)
        return dict(out)

    def listed_only(self) -> list[str]:
        """Skills that appear only in a skills list, with no supporting sentence."""
        return sorted(s for s in self.skills if not self.evidence.get(s))


def find_skills(text: str, taxonomy_path=config.SKILLS_FILE) -> list[tuple[str, str, str, int, int]]:
    """Find non-overlapping skill matches in one text.

    Purpose: low-level matcher shared by resume and JD extraction.
    Inputs: any text unit; taxonomy path.
    Outputs: [(canonical, category, matched_text, start, end), ...] in text order.
    Assumptions: longest alias wins where matches overlap.
    """
    taken = [False] * (len(text) + 1)
    found = []
    for entry in load_taxonomy(taxonomy_path):   # sorted longest alias first
        for m in entry.pattern.finditer(text):
            s, e = m.span()
            if any(taken[s:e]):
                continue
            for i in range(s, e):
                taken[i] = True
            found.append((entry.canonical, entry.category, m.group(), s, e))
    return sorted(found, key=lambda x: x[3])


def extract_skill_profile(sections: dict[str, str], taxonomy_path=config.SKILLS_FILE) -> SkillProfile:
    """Extract a skill profile from a sectioned document.

    Purpose: resume-side skill extraction with evidence tracking.
    Inputs: dict section -> text (from preprocessing.detect_sections); pass
        {"header": text} for unsectioned text.
    Outputs: SkillProfile.
    Assumptions: a mention inside the "skills" or "certifications" section is
        a listing; a mention elsewhere is evidence of use.
    """
    profile = SkillProfile()
    for section, text in sections.items():
        for sentence in split_sentences(text, min_words=1):
            for canonical, category, matched, _, _ in find_skills(sentence, taxonomy_path):
                profile.mentions.append(SkillMention(canonical, category, matched, sentence, section))
                profile.skills[canonical] = category
                profile.evidence.setdefault(canonical, [])
                if section in EVIDENCE_SECTIONS and sentence not in profile.evidence[canonical]:
                    profile.evidence[canonical].append(sentence)
    return profile
