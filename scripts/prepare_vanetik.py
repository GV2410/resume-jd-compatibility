"""Prepare Study 1 data: Vanetik & Kogan (2023) vacancy–resume dataset.

Downloads the GPL-3.0 dataset at run time (it is not redistributed in this
repository), extracts CV text with the project's own parser, and parses the two
annotators' rank arrays under the primary and the alternative interpretation
(see paper/00_research_design.md).

Usage:  python scripts/prepare_vanetik.py
Outputs:
    data/interim/vanetik_cvs.csv          cv_id, text, n_chars, parse_warnings
    data/interim/vanetik_vacancies.csv    vac_idx, vac_id, title, text
    data/processed/vanetik_pairs.csv      one row per (annotated CV, vacancy)
    results/tables/vanetik_annotation_audit.csv
"""
from __future__ import annotations

import ast
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import config  # noqa: E402
from src.parser import extract_text  # noqa: E402

REPO = "https://github.com/NataliaVanetik/vacancy-resume-matching-dataset.git"
RAW = config.RAW_DIR / "vanetik"


def download() -> Path:
    if not (RAW / "5_vacancies.csv").exists():
        RAW.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "--depth", "1", REPO, str(RAW)], check=True)
    return RAW


def parse_rank_arrays(path: Path) -> dict[str, list[list[int]]]:
    """Read ANNOTATOR_1_RANKINGS / ANNOTATOR_2_RANKINGS from the text file."""
    text = path.read_text(encoding="utf-8", errors="replace")
    out = {}
    for key in ("ANNOTATOR_1_RANKINGS", "ANNOTATOR_2_RANKINGS"):
        m = re.search(key + r"\s*=\s*(\[.*?\]\])", text, re.S)
        body = re.sub(r"#[^\n]*", "", m.group(1))          # drop "#1-5" style comments
        arrays = ast.literal_eval(body)
        assert len(arrays) == 30 and all(len(a) == 5 for a in arrays), key
        out[key] = arrays
    return out


def primary_ranks(arr: list[int]) -> np.ndarray:
    """Primary reading: arr[k] is the rank of vacancy k+1. Ties -> average ranks."""
    return rankdata(arr, method="average")


def alternative_ranks(arr: list[int]) -> np.ndarray | None:
    """Alternative reading: arr lists vacancy numbers best-first.
    Returns rank of each vacancy, or None if arr is not a permutation of 1..5."""
    if sorted(arr) != [1, 2, 3, 4, 5]:
        return None
    ranks = np.empty(5)
    for position, vac in enumerate(arr, start=1):
        ranks[vac - 1] = position
    return ranks


def main():
    raw = download()
    vac = pd.read_csv(raw / "5_vacancies.csv")
    vac = vac.reset_index(drop=True).assign(vac_idx=lambda d: d.index + 1)
    vac = vac.rename(columns={"id": "vac_id", "job_title": "title", "job_description": "text"})
    vac[["vac_idx", "vac_id", "title", "text"]].to_csv(config.INTERIM_DIR / "vanetik_vacancies.csv", index=False)

    rows = []
    for f in sorted((raw / "CV").glob("*.docx"), key=lambda p: int(p.stem)):
        doc = extract_text(f)
        rows.append({"cv_id": int(f.stem), "text": doc.text, "n_chars": len(doc.text),
                     "parse_warnings": "; ".join(doc.warnings)})
    cvs = pd.DataFrame(rows)
    cvs.to_csv(config.INTERIM_DIR / "vanetik_cvs.csv", index=False)

    ann = parse_rank_arrays(raw / "annotations-for-the-first-30-vacancies.txt")
    pairs, audit = [], []
    for i in range(30):
        cv_id = i + 1
        a1, a2 = ann["ANNOTATOR_1_RANKINGS"][i], ann["ANNOTATOR_2_RANKINGS"][i]
        p1, p2 = primary_ranks(a1), primary_ranks(a2)
        q1, q2 = alternative_ranks(a1), alternative_ranks(a2)
        audit.append({"cv_id": cv_id, "a1_raw": str(a1), "a2_raw": str(a2),
                      "a1_is_permutation": q1 is not None, "a2_is_permutation": q2 is not None,
                      "a1_has_ties": len(set(a1)) < 5, "a2_has_ties": len(set(a2)) < 5})
        for k in range(5):
            alt = [r[k] for r in (q1, q2) if r is not None]
            pairs.append({
                "cv_id": cv_id, "vac_idx": k + 1, "vac_id": int(vac.loc[k, "vac_id"]),
                "a1_rank": p1[k], "a2_rank": p2[k], "mean_rank": (p1[k] + p2[k]) / 2,
                "alt_a1_rank": q1[k] if q1 is not None else np.nan,
                "alt_a2_rank": q2[k] if q2 is not None else np.nan,
                "alt_mean_rank": float(np.mean(alt)) if alt else np.nan,
            })
    pairs = pd.DataFrame(pairs)
    # Binary target for the supervised models: consensus rank within the top two.
    pairs["consensus_rank"] = pairs.groupby("cv_id")["mean_rank"].rank(method="min")
    pairs["top2"] = (pairs["consensus_rank"] <= 2).astype(int)
    pairs.to_csv(config.PROCESSED_DIR / "vanetik_pairs.csv", index=False)
    audit = pd.DataFrame(audit)
    audit.to_csv(config.TABLES_DIR / "vanetik_annotation_audit.csv", index=False)

    print(f"CVs: {len(cvs)} (annotated: 30); vacancies: {len(vac)}; labelled pairs: {len(pairs)}")
    print(f"Non-permutation arrays: A1 {int((~audit.a1_is_permutation).sum())}, "
          f"A2 {int((~audit.a2_is_permutation).sum())}")
    print(f"CVs with any parse warning: {int((cvs.parse_warnings != '').sum())}")
    print(f"Share of pairs labelled top2: {pairs.top2.mean():.3f}")


if __name__ == "__main__":
    main()
