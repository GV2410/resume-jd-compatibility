"""Skill taxonomy and normalization (pipeline stage: Skill Ontology /
Skill Normalization).

Alias syntax in data/skills/skills_seed.csv (column `aliases`, ';'-separated):
    plain text  -> case-insensitive match, e.g. "scikit learn"
    cs:<text>   -> case-sensitive match, for ambiguous short forms ("R", "Excel")
    re:<regex>  -> case-insensitive regular expression ("sales(?!\\s+tax)")

The seed file is a hand-curated starting point, not ESCO or O*NET. Phase 7
extends it with those taxonomies via `merge_external_taxonomy`; the paper must
report which taxonomy version was used.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import pandas as pd

from . import config

# Characters that count as part of a skill token (so "C" does not match "C++").
_TOKEN_CHARS = r"A-Za-z0-9+#"
_SHORT_EXTRA = r"&\-/.'"  # extra guards for one/two-letter aliases ("R&D", "C-level")


@dataclass(frozen=True)
class SkillEntry:
    canonical: str
    category: str           # technical | tool | domain | soft
    alias: str
    pattern: re.Pattern


def _compile_alias(raw: str) -> tuple[str, re.Pattern]:
    raw = raw.strip()
    if raw.startswith("re:"):
        body, flags = raw[3:], re.I
    elif raw.startswith("cs:"):
        body, flags = re.escape(raw[3:]), 0
    else:
        body, flags = re.escape(raw).replace(r"\ ", r"[\s\-]+"), re.I
    plain = raw[3:] if raw[:3] in {"re:", "cs:"} else raw
    if len(plain) <= 2:
        # Short forms ("R", "C", "ML"): reject "R&D", "C-level", "B.R", but allow a
        # sentence-final full stop ("... in R.") — only "R.x" style tokens are blocked.
        before = rf"(?<![{_TOKEN_CHARS}{_SHORT_EXTRA}])"
        after = rf"(?![{_TOKEN_CHARS}&\-/'])(?!\.[A-Za-z0-9])"
    else:
        before, after = rf"(?<![{_TOKEN_CHARS}])", rf"(?![{_TOKEN_CHARS}])"
    pattern = re.compile(rf"{before}(?:{body}){after}", flags)
    return plain, pattern


def load_taxonomy(path: Path | str = config.SKILLS_FILE) -> list[SkillEntry]:
    """Load the skill taxonomy as compiled alias patterns.

    Purpose: single source of truth for what counts as a skill.
    Inputs: CSV with columns canonical, category, aliases.
    Outputs: list of SkillEntry, longest aliases first (so "machine learning"
        wins over "learning"-style partial overlaps).
    Assumptions: canonical names are unique; every row has at least one alias.
    """
    return list(_load_cached(str(path)))


@lru_cache(maxsize=4)
def _load_cached(path: str) -> tuple[SkillEntry, ...]:
    df = pd.read_csv(path)
    required = {"canonical", "category", "aliases"}
    if not required.issubset(df.columns):
        raise ValueError(f"Taxonomy file must have columns {required}")
    if df["canonical"].duplicated().any():
        dups = df.loc[df["canonical"].duplicated(), "canonical"].tolist()
        raise ValueError(f"Duplicate canonical skills: {dups}")
    entries = []
    for row in df.itertuples(index=False):
        for raw in str(row.aliases).split(";"):
            if raw.strip():
                alias, pattern = _compile_alias(raw)
                entries.append(SkillEntry(row.canonical, row.category, alias, pattern))
    entries.sort(key=lambda e: -len(e.alias))
    return tuple(entries)


def canonical_categories(path: Path | str = config.SKILLS_FILE) -> dict[str, str]:
    """Map canonical skill -> category."""
    return {e.canonical: e.category for e in load_taxonomy(path)}


def canonicalize(term: str, path: Path | str = config.SKILLS_FILE) -> str | None:
    """Return the canonical skill for a free-text term, or None if unknown.

    Used when the user edits the extracted skill list in the app, so that
    "sklearn" and "scikit-learn" are counted as the same skill.
    """
    for entry in load_taxonomy(path):
        m = entry.pattern.fullmatch(term.strip())
        if m:
            return entry.canonical
    return None


def suggest_canonical(term: str, encoder, top_k: int = 3,
                      path: Path | str = config.SKILLS_FILE) -> list[tuple[str, float]]:
    """Nearest canonical skills to an unknown term by embedding similarity.

    Purpose: help curate the taxonomy (Phase 7) by proposing mappings for
        unmatched phrases. Suggestions are reviewed by a human before being
        added to the taxonomy; they are never applied automatically.
    Inputs: term; an encoder with `.encode(list[str]) -> np.ndarray` (L2-normalised).
    Outputs: [(canonical, cosine), ...] best first.
    """
    import numpy as np
    canon = sorted({e.canonical for e in load_taxonomy(path)})
    vecs = encoder.encode([term] + canon)
    sims = vecs[1:] @ vecs[0]
    order = np.argsort(-sims)[:top_k]
    return [(canon[i], float(sims[i])) for i in order]


def merge_external_taxonomy(seed: pd.DataFrame, external: pd.DataFrame,
                            label_col: str, category: str = "technical",
                            alt_labels_col: str | None = None) -> pd.DataFrame:
    """Append skills from an external taxonomy (e.g. ESCO, O*NET) to the seed.

    Purpose: Phase 7 taxonomy extension with documented provenance.
    Inputs: seed dataframe; external dataframe; the column holding the
        preferred label; optional column of alternative labels separated by
        newlines or '|'.
    Outputs: combined dataframe; seed rows win on name clashes.
    Assumptions: external labels are reviewed for ambiguity (very short or
        very generic labels such as "planning" inflate false positives).
    """
    rows = []
    existing = set(seed["canonical"].str.lower())
    for _, r in external.iterrows():
        label = str(r[label_col]).strip()
        if not label or label.lower() in existing:
            continue
        aliases = [label.lower()]
        if alt_labels_col and pd.notna(r.get(alt_labels_col)):
            aliases += [a.strip().lower() for a in re.split(r"[\n|]", str(r[alt_labels_col])) if a.strip()]
        rows.append({"canonical": label, "category": category, "aliases": ";".join(dict.fromkeys(aliases))})
        existing.add(label.lower())
    return pd.concat([seed, pd.DataFrame(rows)], ignore_index=True)
