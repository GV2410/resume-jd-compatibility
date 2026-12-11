"""Experience and education extraction (pipeline stage:
Skill / Education / Experience Extraction).

All rules are deterministic so that their accuracy can be measured against the
gold-standard sample (RQ1): years of experience by mean absolute error, degree
level by accuracy.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date

_MONTHS = {
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
    "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12,
}
_MONTH_NAME = (r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|"
               r"aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)")
_YEAR = r"(?:19[7-9]\d|20[0-4]\d)"
_DATE = (rf"(?:{_MONTH_NAME}\.?\s*,?\s*'?{_YEAR}"
         rf"|(?:0?[1-9]|1[0-2])\s*[/.\-]\s*{_YEAR}"
         rf"|{_YEAR})")
_OPEN_END = r"(?:present|current(?:ly)?|now|today|till\s+date|to\s+date|ongoing)"
_RANGE = re.compile(
    rf"(?P<start>{_DATE})\s*(?:-|–|—|to|until|till|~)\s*(?P<end>{_DATE}|{_OPEN_END})",
    re.I,
)
_STATED_YEARS = re.compile(
    r"(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)\s*(?:of\s+)?(?:\w+\s+){0,3}?(?:experience|exp\b)",
    re.I,
)
_WORD_NUMBERS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
                 "seven": 7, "eight": 8, "nine": 9, "ten": 10}


def _parse_date(token: str, reference: date) -> tuple[int, int] | None:
    t = token.strip().lower().replace("'", "")
    if re.fullmatch(_OPEN_END, t, re.I):
        return reference.year, reference.month
    m = re.match(rf"({_MONTH_NAME})\.?\s*,?\s*({_YEAR})", t, re.I)
    if m:
        return int(m.group(2)), _MONTHS[m.group(1)[:3].lower()]
    m = re.match(rf"(0?[1-9]|1[0-2])\s*[/.\-]\s*({_YEAR})", t)
    if m:
        return int(m.group(2)), int(m.group(1))
    m = re.fullmatch(_YEAR, t)
    if m:
        return int(t), 6  # year-only dates are treated as mid-year (documented assumption)
    return None


def _merge_intervals(intervals: list[tuple[int, int]]) -> int:
    """Total months covered by possibly overlapping [start, end] month indices."""
    if not intervals:
        return 0
    intervals.sort()
    total, (cur_s, cur_e) = 0, intervals[0]
    for s, e in intervals[1:]:
        if s <= cur_e:
            cur_e = max(cur_e, e)
        else:
            total += cur_e - cur_s
            cur_s, cur_e = s, e
    return total + (cur_e - cur_s)


@dataclass
class ExperienceEstimate:
    years: float | None
    method: str            # "date_ranges", "stated", or "none"
    n_ranges: int
    stated_years: float | None


def estimate_experience_years(experience_text: str, fallback_text: str = "",
                              reference: date | None = None) -> ExperienceEstimate:
    """Estimate a candidate's total professional experience in years.

    Purpose: candidate-side input to the experience-compatibility features.
    Inputs:
        experience_text: text of the experience section (preferred source).
        fallback_text: summary text, searched for statements like "5+ years".
        reference: date used for "Present"; pass the resume's collection date
            for historical corpora, otherwise today is used.
    Outputs: ExperienceEstimate (years may be None when nothing is found).
    Assumptions: overlapping jobs are merged, not double counted; year-only
        dates are mid-year; ranges outside 1970–reference are discarded.
        Internships count as experience (a choice to revisit with annotators).
    """
    reference = reference or date.today()
    ref_idx = reference.year * 12 + reference.month
    intervals = []
    for m in _RANGE.finditer(experience_text or ""):
        s, e = _parse_date(m.group("start"), reference), _parse_date(m.group("end"), reference)
        if not s or not e:
            continue
        s_idx, e_idx = s[0] * 12 + s[1], e[0] * 12 + e[1]
        if s_idx <= e_idx <= ref_idx and (e_idx - s_idx) <= 45 * 12:
            intervals.append((s_idx, e_idx))
    stated = [float(x) for x in _STATED_YEARS.findall(fallback_text or "")]
    stated_years = max(stated) if stated else None
    if intervals:
        return ExperienceEstimate(round(_merge_intervals(intervals) / 12, 2), "date_ranges",
                                  len(intervals), stated_years)
    if stated_years is not None:
        return ExperienceEstimate(stated_years, "stated", 0, stated_years)
    return ExperienceEstimate(None, "none", 0, None)


def extract_required_years(jd_text: str) -> float | None:
    """Minimum years of experience a JD asks for, or None if not stated.

    Handles "3+ years", "3-5 years" (takes 3), "at least two years".
    Assumption: when several numbers appear, the smallest stated minimum is the
    requirement (larger numbers are usually for preferred/senior tracks).
    """
    text = jd_text.lower()
    for word, num in _WORD_NUMBERS.items():
        text = re.sub(rf"\b{word}\b(?=\s*\+?\s*(?:years?|yrs?))", str(num), text)
    pattern = re.compile(
        r"(\d+(?:\.\d+)?)\s*\+?\s*(?:(?:-|–|to)\s*\d+(?:\.\d+)?\s*)?\+?\s*(?:years?|yrs?)"
        r"(?:\s+of)?(?:\s+\w+){0,4}?\s+(?:experience|exp\b|working)",
    )
    values = [float(m.group(1)) for m in pattern.finditer(text) if float(m.group(1)) <= 30]
    return min(values) if values else None


# ---------------------------------------------------------------- education

DEGREE_LEVELS = {0: "none stated", 1: "diploma/associate", 2: "bachelor", 3: "master", 4: "doctorate"}
_DEGREE_PATTERNS = [
    (4, r"\bph\.?\s?d\b|\bdoctorate\b|\bdoctor of philosophy\b"),
    (3, r"\bmaster'?s?\b|\bm\.?\s?sc\b|\bm\.?\s?tech\b|\bmba\b|\bmca\b|\bgraduate degree\b|"
        r"\bpost[- ]?graduate\b|\bm\.s\.|\bms\b(?=\s+(?:in|degree))"),
    (2, r"\bbachelor'?s?\b|\bb\.?\s?sc\b|\bb\.?\s?tech\b|\bbca\b|\bb\.?\s?com\b|\bb\.e\.|"
        r"\bb\.s\.|\bbs\b(?=\s+(?:in|degree))|\bba\b(?=\s+(?:in|degree))|\bundergraduate\b|"
        r"\bdegree in\b"),
    (1, r"\bdiploma\b|\bassociate'?s?\s+degree\b|\bassociate of\b"),
]


def degree_levels_mentioned(text: str) -> list[int]:
    """All degree levels (1–4) mentioned in the text."""
    low = (text or "").lower()
    return sorted({lvl for lvl, pat in _DEGREE_PATTERNS if re.search(pat, low)})


def candidate_degree_level(education_text: str) -> int:
    """Highest degree level in a resume's education section (0 if none).

    Assumption: an in-progress degree counts at its level; students in the
    final year are therefore matched to bachelor-level requirements.
    """
    levels = degree_levels_mentioned(education_text)
    return max(levels) if levels else 0


def required_degree_level(jd_text: str) -> tuple[int, bool]:
    """(minimum degree level required, flexible flag) for a JD.

    "Bachelor's or Master's" -> bachelor. The flag is True when the JD accepts
    equivalent experience instead of a degree.
    """
    levels = degree_levels_mentioned(jd_text)
    flexible = bool(re.search(r"or equivalent|equivalent (?:practical )?experience", jd_text or "", re.I))
    return (min(levels) if levels else 0), flexible
