"""Dataset auditing and leakage control (Phase 2; paper §3.2, §5.2).

Random row-level splits of pair datasets overestimate performance when the
same resume or JD text appears on both sides of the split: the model can
memorise document-specific vocabulary. These helpers measure that overlap and
build splits in which no resume and no JD is shared between train and test.
"""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors

from . import config


def text_id(text: str) -> str:
    """Stable id for a document: hash of whitespace-normalised, lowercased text."""
    norm = " ".join(str(text).lower().split())
    return hashlib.sha1(norm.encode("utf-8")).hexdigest()[:12]


def audit_pairs(df: pd.DataFrame, resume_col: str, jd_col: str, label_col: str | None = None,
                split_col: str | None = None) -> dict:
    """Summary of document reuse, duplicates and split overlap in a pair table.

    Outputs: dict of counts and ratios, ready to save as a one-row CSV.
    """
    r_ids, j_ids = df[resume_col].map(text_id), df[jd_col].map(text_id)
    out = {
        "n_pairs": int(len(df)),
        "n_unique_resumes": int(r_ids.nunique()),
        "n_unique_jds": int(j_ids.nunique()),
        "mean_pairs_per_resume": float(len(df) / max(r_ids.nunique(), 1)),
        "mean_pairs_per_jd": float(len(df) / max(j_ids.nunique(), 1)),
        "exact_duplicate_pairs": int(pd.Series(list(zip(r_ids, j_ids))).duplicated().sum()),
        "missing_resume_text": int(df[resume_col].isna().sum()),
        "missing_jd_text": int(df[jd_col].isna().sum()),
    }
    if label_col:
        for k, v in df[label_col].value_counts(normalize=True).items():
            out[f"label_share_{k}"] = round(float(v), 4)
        # conflicting labels for the same (resume, JD) pair
        g = pd.DataFrame({"r": r_ids, "j": j_ids, "y": df[label_col]}).groupby(["r", "j"])["y"].nunique()
        out["pairs_with_conflicting_labels"] = int((g > 1).sum())
    if split_col:
        splits = df[split_col].unique().tolist()
        if len(splits) == 2:
            a, b = (df[split_col] == splits[0]), (df[split_col] == splits[1])
            out["resumes_in_both_splits"] = int(len(set(r_ids[a]) & set(r_ids[b])))
            out["jds_in_both_splits"] = int(len(set(j_ids[a]) & set(j_ids[b])))
            out["test_pairs_with_seen_resume"] = float(r_ids[b].isin(set(r_ids[a])).mean())
            out["test_pairs_with_seen_jd"] = float(j_ids[b].isin(set(j_ids[a])).mean())
    return out


def near_duplicates(texts: pd.Series, threshold: float = 0.9) -> pd.DataFrame:
    """Pairs of distinct documents with TF-IDF cosine >= threshold.

    Purpose: detect template resumes and reposted JDs that exact hashing misses.
    Outputs: dataframe (i, j, cosine) using the positional index of `texts`.
    Assumptions: word 1–2-gram TF-IDF; 0.9 is a conventional starting
        threshold — inspect a sample of flagged pairs before removing anything.
    """
    uniq = texts.drop_duplicates()
    if len(uniq) < 2:
        return pd.DataFrame(columns=["i", "j", "cosine"])
    X = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True).fit_transform(uniq.astype(str))
    nn = NearestNeighbors(n_neighbors=min(6, len(uniq)), metric="cosine").fit(X)
    dist, idx = nn.kneighbors(X)
    rows = []
    pos = list(uniq.index)
    for a in range(len(uniq)):
        for d, b in zip(dist[a][1:], idx[a][1:]):
            if 1 - d >= threshold and a < b:
                rows.append((pos[a], pos[b], round(1 - d, 4)))
    return pd.DataFrame(rows, columns=["i", "j", "cosine"])


def connected_component_groups(df: pd.DataFrame, resume_col: str, jd_col: str) -> pd.Series:
    """Group id per row such that rows sharing a resume OR a JD share a group.

    Splitting by these groups guarantees train and test share no resume and no
    JD (a "doubly disjoint" split). Implemented with union–find.
    """
    parent: dict[str, str] = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    r_ids = "r_" + df[resume_col].map(text_id)
    j_ids = "j_" + df[jd_col].map(text_id)
    for r, j in zip(r_ids, j_ids):
        union(r, j)
    return pd.Series([find(r) for r in r_ids], index=df.index, name="component")


def doubly_disjoint_split(df: pd.DataFrame, resume_col: str, jd_col: str, test_size: float = 0.2,
                          seed: int = config.RANDOM_SEED) -> tuple[pd.Index, pd.Index, dict]:
    """Train/test split with no shared resume or JD.

    Outputs: (train_index, test_index, info). If one giant component contains
    most rows (common in heavily reused pair datasets), a clean split is not
    possible without discarding pairs; info reports the component sizes so the
    decision is made explicitly and documented.
    """
    comp = connected_component_groups(df, resume_col, jd_col)
    sizes = comp.value_counts()
    rng = np.random.default_rng(seed)
    order = rng.permutation(sizes.index.to_numpy())
    target, test_groups, n = test_size * len(df), [], 0
    for g in order:
        if n >= target:
            break
        if sizes[g] <= target - n + 0.05 * len(df):
            test_groups.append(g)
            n += sizes[g]
    test_mask = comp.isin(test_groups)
    info = {"n_components": int(len(sizes)), "largest_component_rows": int(sizes.iloc[0]),
            "largest_component_share": float(sizes.iloc[0] / len(df)),
            "achieved_test_share": float(test_mask.mean())}
    return df.index[~test_mask], df.index[test_mask], info
