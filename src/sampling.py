"""Pair sampling and annotation sheets (Phase 3; paper §3.2).

Why pooled sampling: if candidate resumes for each JD were chosen only by the
SBERT matcher, the annotated set would over-represent pairs SBERT already
ranks highly, biasing the SBERT-vs-TF-IDF comparison. Candidates are therefore
drawn from several sources (lexical top hits, semantic top hits, random),
the source is recorded, and each resume is used in at most one pair so that a
JD-grouped split is also resume-disjoint.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from . import config
from .jd_parser import parse_jd
from .preprocessing import lexical_normalize, mask_pii, normalize_text


def pooled_pairs(jds: pd.DataFrame, resumes: pd.DataFrame, per_jd: int = 10,
                 quotas: dict[str, float] | None = None, encoder=None,
                 seed: int = config.RANDOM_SEED) -> pd.DataFrame:
    """Select resume candidates for each JD from several sources.

    Inputs:
        jds: columns jd_id, jd_text
        resumes: columns resume_id, resume_text
        per_jd: resumes per JD
        quotas: share per source, default lexical 0.4 / semantic 0.3 / random 0.3
            (semantic quota moves to random when no encoder is given)
        encoder: optional SBERT encoder for the semantic source
    Outputs: dataframe pair_id, jd_id, resume_id, source.
    Assumptions: len(resumes) >= per_jd * len(jds).
    """
    quotas = dict(quotas or {"lexical": 0.4, "semantic": 0.3, "random": 0.3})
    if encoder is None:
        quotas["random"] = quotas.get("random", 0) + quotas.pop("semantic", 0)
    if len(resumes) < per_jd * len(jds):
        raise ValueError("Not enough resumes to use each resume at most once.")
    rng = np.random.default_rng(seed)
    r_texts = resumes["resume_text"].astype(str).map(lexical_normalize).tolist()
    j_texts = jds["jd_text"].astype(str).map(lexical_normalize).tolist()
    vec = TfidfVectorizer(stop_words="english", sublinear_tf=True, min_df=1).fit(r_texts + j_texts)
    lex = (vec.transform(j_texts) @ vec.transform(r_texts).T).toarray()
    sem = None
    if encoder is not None:
        sem = encoder.encode(jds["jd_text"].astype(str).tolist()) @ encoder.encode(
            resumes["resume_text"].astype(str).tolist()).T

    used: set[int] = set()
    rows = []
    for j in rng.permutation(len(jds)):          # random JD order spreads good resumes fairly
        counts = {k: int(round(v * per_jd)) for k, v in quotas.items()}
        counts["random"] += per_jd - sum(counts.values())
        chosen: list[tuple[int, str]] = []

        def take(order, source, k):
            for r in order:
                if k == 0:
                    break
                if r not in used and r not in {c for c, _ in chosen}:
                    chosen.append((r, source))
                    k -= 1

        take(np.argsort(-lex[j]), "lexical", counts.get("lexical", 0))
        if sem is not None:
            take(np.argsort(-sem[j]), "semantic", counts.get("semantic", 0))
        take(rng.permutation(len(resumes)), "random", per_jd - len(chosen))
        for r, source in chosen:
            used.add(r)
            rows.append({"jd_id": jds.iloc[j]["jd_id"], "resume_id": resumes.iloc[r]["resume_id"],
                         "source": source})
    out = pd.DataFrame(rows)
    out.insert(0, "pair_id", [f"P{i:05d}" for i in range(len(out))])
    return out


def annotation_sheets(pairs: pd.DataFrame, jds: pd.DataFrame, resumes: pd.DataFrame,
                      double_share: float = 0.25, requirement_share: float = 0.3,
                      annotators: tuple[str, str] = ("A1", "A2"),
                      seed: int = config.RANDOM_SEED) -> dict[str, pd.DataFrame]:
    """Build blinded annotation sheets.

    Outputs:
        pair_sheet_<annotator>: one row per pair to label (grade 0/1/2), texts
            PII-masked, shuffled, with NO system scores and NO sampling source.
        requirement_sheet: JD requirement units for a subset of pairs, to be
            marked Met / Partial / Unmet (calibrates thresholds; evaluates gaps).
        key: pair_id -> jd_id, resume_id, source, double-annotation flag
            (kept away from annotators).
    """
    rng = np.random.default_rng(seed)
    pairs = pairs.copy()
    n = len(pairs)
    double = rng.random(n) < double_share
    pairs["double_annotated"] = double
    # Primary annotator alternates; the double-annotated subset goes to both.
    primary = np.where(np.arange(n) % 2 == 0, annotators[0], annotators[1])
    jd_text = jds.set_index("jd_id")["jd_text"]
    r_text = resumes.set_index("resume_id")["resume_text"]

    def masked(t):
        return mask_pii(normalize_text(str(t)))[0]

    base = pairs.assign(jd_text=pairs["jd_id"].map(jd_text).map(masked),
                        resume_text=pairs["resume_id"].map(r_text).map(masked))
    cols = ["pair_id", "jd_text", "resume_text"]
    sheets = {}
    for a in annotators:
        mask = (primary == a) | double
        s = base.loc[mask, cols].sample(frac=1, random_state=seed).reset_index(drop=True)
        s["relevance_grade_0_1_2"] = ""
        s["confidence_1_3"] = ""
        s["notes"] = ""
        s["annotator"] = a
        sheets[f"pair_sheet_{a}"] = s

    req_rows = []
    subset = pairs.sample(frac=requirement_share, random_state=seed)
    for _, p in subset.iterrows():
        jd = parse_jd(jd_text[p["jd_id"]])
        for u in jd.requirements:
            req_rows.append({"pair_id": p["pair_id"], "req_id": u.req_id, "requirement": u.text,
                             "parser_importance": u.importance, "status_met_partial_unmet": "",
                             "evidence_quote": ""})
    sheets["requirement_sheet"] = pd.DataFrame(req_rows)
    sheets["key"] = pairs.assign(primary_annotator=primary)
    return sheets
