"""Text cleaning, PII masking, sentence units and section detection.

Design note: text passed to the Sentence-Transformer is NOT lowercased or
stripped of stopwords. Transformer encoders are trained on natural text, so
that preprocessing is applied only to the lexical (keyword/TF-IDF) path.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

# ---------------------------------------------------------------- cleaning

_LIGATURES = {"\ufb01": "fi", "\ufb02": "fl", "\ufb00": "ff", "\ufb03": "ffi", "\ufb04": "ffl"}
_BULLETS = r"[\u2022\u2023\u25aa\u25cf\u25e6\u2043\u2219\u00b7\u27a2\u25ba\u2713\u2714\uf0b7\uf0a7]"


def normalize_text(text: str) -> str:
    """Normalise raw extracted text while keeping its natural form.

    Purpose: remove extraction artefacts (ligatures, odd bullets, repeated
        whitespace) without destroying sentence structure.
    Inputs: raw text from parser.extract_text.
    Outputs: cleaned text with one bullet/line per line.
    Assumptions: case and punctuation are kept (needed by the embedder).
    """
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", text)
    for k, v in _LIGATURES.items():
        text = text.replace(k, v)
    text = re.sub(_BULLETS, "\n", text)
    text = text.replace("\r", "\n").replace("\t", " ")
    text = re.sub(r"[ \u00a0]{2,}", " ", text)
    text = re.sub(r"\n\s*\n+", "\n", text)
    return "\n".join(line.strip() for line in text.split("\n")).strip()


def lexical_normalize(text: str) -> str:
    """Lowercase and simplify text for the lexical (keyword / TF-IDF) path only."""
    text = text.lower()
    text = re.sub(r"[^a-z0-9+#./\-\s]", " ", text)
    # keep "node.js", "ci/cd", "scikit-learn"; drop sentence-final or dangling . / -
    text = re.sub(r"(?<![a-z0-9])[./\-]+|[./\-]+(?![a-z0-9])", " ", text)
    return re.sub(r"\s+", " ", text).strip()


# ---------------------------------------------------------------- PII

_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
_URL = re.compile(r"(?:https?://|www\.)\S+|(?:linkedin|github)\.com/\S+", re.I)
_PHONE_CANDIDATE = re.compile(r"\+?\(?\d[\d\s().-]{8,}\d")


def mask_pii(text: str, known_names: list[str] | None = None) -> tuple[str, dict[str, int]]:
    """Mask e-mails, URLs, phone numbers and (optionally) names.

    Purpose: keep personal identifiers out of features, logs and annotation
        sheets, and blind annotators to candidate identity.
    Inputs: text; optional list of names to mask explicitly.
    Outputs: (masked_text, counts of each masked type).
    Assumptions: phone numbers contain 10–15 digits, so year ranges such as
        "2017-2019" are not masked. The first-line name heuristic is imperfect
        and its failure rate should be checked on the annotation pool.
    """
    counts = {"email": 0, "url": 0, "phone": 0, "name": 0}

    def _sub(pattern, label, s):
        new, n = pattern.subn(f"[{label.upper()}]", s)
        counts[label] += n
        return new

    text = _sub(_EMAIL, "email", text)
    text = _sub(_URL, "url", text)

    def _phone(m):
        digits = re.sub(r"\D", "", m.group())
        if 10 <= len(digits) <= 15:
            counts["phone"] += 1
            return "[PHONE]"
        return m.group()

    text = _PHONE_CANDIDATE.sub(_phone, text)

    for name in known_names or []:
        if name and name.strip():
            text, n = re.subn(re.escape(name.strip()), "[NAME]", text, flags=re.I)
            counts["name"] += n

    # Heuristic: a first line of 2–4 capitalised words is usually the name.
    lines = text.split("\n")
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        words = line.strip().split()
        if (2 <= len(words) <= 4 and all(w[:1].isupper() for w in words)
                and not any(ch.isdigit() for ch in line)
                and match_section_header(line)[0] is None):
            lines[i] = "[NAME]"
            counts["name"] += 1
        break
    return "\n".join(lines), counts


# ---------------------------------------------------------------- sentences

def split_sentences(text: str, min_words: int = 2) -> list[str]:
    """Split text into sentence-like units (bullets, lines, sentences).

    Purpose: create the units used for requirement-level matching and for
        evidence display.
    Inputs: normalised text.
    Outputs: list of units with at least `min_words` words.
    Assumptions: resumes are bullet/line oriented; a line is a unit unless it
        contains several full sentences.
    """
    units = []
    for line in text.split("\n"):
        line = line.strip(" -*|")
        if not line:
            continue
        parts = re.split(r"(?<=[.!?;])\s+(?=[A-Z(])", line)
        for p in parts:
            p = p.strip()
            if len(p.split()) >= min_words:
                units.append(p)
    return units


# ---------------------------------------------------------------- sections

SECTION_ALIASES: dict[str, list[str]] = {
    "summary": ["professional summary", "career summary", "executive summary", "summary",
                "professional profile", "profile", "career objective", "objective", "about me"],
    "skills": ["technical skills", "core skills", "key skills", "skills summary", "skills",
               "core competencies", "competencies", "core qualifications", "highlights",
               "technical proficiencies", "tools and technologies", "technologies", "skill highlights"],
    "experience": ["professional experience", "work experience", "relevant experience",
                   "employment history", "work history", "career history", "internship experience",
                   "internships", "employment", "experience"],
    "education": ["academic qualifications", "educational qualifications", "education and training",
                  "academic background", "education", "academics", "qualifications"],
    "projects": ["academic projects", "personal projects", "key projects", "project experience", "projects"],
    "certifications": ["licenses and certifications", "certifications and training", "certifications",
                       "certificates", "courses", "training"],
    "achievements": ["awards and achievements", "achievements", "accomplishments", "awards", "honors"],
    "publications": ["publications"],
    "languages": ["languages"],
    "interests": ["extracurricular activities", "volunteer experience", "volunteering", "interests",
                  "hobbies", "activities"],
}
CORE_SECTIONS = ("experience", "education", "skills")

_ALIAS_LIST = sorted(
    ((alias, sec) for sec, aliases in SECTION_ALIASES.items() for alias in aliases),
    key=lambda x: -len(x[0]),
)


def match_section_header(line: str) -> tuple[str | None, str]:
    """Return (section_name, remaining_content) if the line starts a section.

    Handles: a header alone on a line ("Skills:"), header plus content
    ("SKILLS Python, SQL" or "Skills: Python"), and headers fused to the next
    word by lossy extraction ("SummaryHighly motivated ...").
    """
    stripped = line.strip().strip("#*_:|- ").strip()
    if not stripped:
        return None, ""
    low = stripped.lower()
    for alias, section in _ALIAS_LIST:
        if low == alias:
            return section, ""
        if not low.startswith(alias):
            continue
        head, rest = stripped[: len(alias)], stripped[len(alias):]
        if re.match(r"^\s*[:|\-–]\s*", rest):                      # "Skills: Python"
            return section, re.sub(r"^\s*[:|\-–]\s*", "", rest)
        if head.isupper() and rest.startswith(" ") and len(alias) > 3:  # "SKILLS Python"
            return section, rest.strip()
        if head.istitle() and re.match(r"^[A-Z0-9]", rest):         # "SummaryHighly"
            return section, rest
    return None, ""


_FUSED_MIDLINE = re.compile(
    r"(?<=[a-z.)])(" + "|".join(
        re.escape(a.title()) for a, _ in _ALIAS_LIST if len(a) > 5
    ) + r")(?=[A-Z0-9])"
)


def repair_fused_headers(text: str) -> str:
    """Insert a line break before section headers glued mid-line to the
    previous word (e.g. '...target market.ExperienceCompany'), a pattern seen
    in scraped resume corpora. Only Title-case aliases longer than 5 letters are
    used, to limit false splits."""
    return _FUSED_MIDLINE.sub(lambda m: "\n" + m.group(1), text)


def detect_sections(text: str) -> dict[str, str]:
    """Split a resume into named sections.

    Purpose: section-aware extraction (experience years only from experience,
        degrees from education) and the section-completeness feature.
    Inputs: normalised resume text.
    Outputs: dict section_name -> text. Text before the first header is stored
        under "header". Repeated sections are concatenated.
    Assumptions: headers are short lines or line prefixes drawn from
        SECTION_ALIASES. Detection accuracy must be measured on the gold set
        (Phase 6) before section-level results are reported.
    """
    sections: dict[str, list[str]] = {"header": []}
    current = "header"
    for line in text.split("\n"):
        name, rest = match_section_header(line) if len(line.split()) <= 8 or line[:1].isupper() else (None, "")
        if name and (len(line.split()) <= 6 or rest):
            current = name
            sections.setdefault(current, [])
            if rest:
                sections[current].append(rest)
        else:
            sections.setdefault(current, []).append(line)
    return {k: "\n".join(v).strip() for k, v in sections.items() if "\n".join(v).strip()}


def section_completeness(sections: dict[str, str]) -> float:
    """Share of core sections (experience, education, skills) that are present."""
    return sum(1 for s in CORE_SECTIONS if s in sections) / len(CORE_SECTIONS)
