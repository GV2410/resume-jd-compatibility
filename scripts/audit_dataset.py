"""Phase 2: audit a resume–JD pair dataset for reuse and leakage.

Default target: the Hugging Face dataset cnamuangtoun/resume-job-description-fit
(8,000 labelled pairs). Any CSV can be audited with --csv.

    python scripts/audit_dataset.py                          # HF dataset
    python scripts/audit_dataset.py --csv data/raw/x.csv --resume-col r --jd-col j --label-col y --split-col split
    add --truncation to measure how many documents exceed the SBERT input limit

Outputs (results/tables/):
    dataset_audit_<name>.csv            reuse, duplicates, conflicts, split overlap
    dataset_near_duplicates_<name>.csv  near-duplicate resume and JD pairs
    dataset_truncation_<name>.csv       token-length summary (with --truncation)
These are real measurements of the dataset and can be reported directly.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import config  # noqa: E402
from src.data_audit import audit_pairs, doubly_disjoint_split, near_duplicates  # noqa: E402


def load_hf() -> pd.DataFrame:
    from datasets import load_dataset
    ds = load_dataset("cnamuangtoun/resume-job-description-fit")
    frames = [ds[s].to_pandas().assign(split=s) for s in ds]
    return pd.concat(frames, ignore_index=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv")
    ap.add_argument("--name", default="hf_resume_jd_fit")
    ap.add_argument("--resume-col", default="resume_text")
    ap.add_argument("--jd-col", default="job_description_text")
    ap.add_argument("--label-col", default="label")
    ap.add_argument("--split-col", default="split")
    ap.add_argument("--truncation", action="store_true")
    a = ap.parse_args()

    df = pd.read_csv(a.csv) if a.csv else load_hf()
    for c in (a.resume_col, a.jd_col):
        if c not in df.columns:
            sys.exit(f"Column '{c}' not found. Available: {list(df.columns)}")
    label = a.label_col if a.label_col in df.columns else None
    split = a.split_col if a.split_col in df.columns else None

    audit = audit_pairs(df, a.resume_col, a.jd_col, label, split)
    _, _, info = doubly_disjoint_split(df, a.resume_col, a.jd_col)
    audit.update({f"disjoint_{k}": v for k, v in info.items()})

    nd_r = near_duplicates(df[a.resume_col].astype(str)).assign(doc="resume")
    nd_j = near_duplicates(df[a.jd_col].astype(str)).assign(doc="jd")
    audit["near_duplicate_resume_pairs_0.9"] = int(len(nd_r))
    audit["near_duplicate_jd_pairs_0.9"] = int(len(nd_j))

    out = config.TABLES_DIR
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([audit]).T.rename(columns={0: "value"}).to_csv(out / f"dataset_audit_{a.name}.csv")
    pd.concat([nd_r, nd_j]).to_csv(out / f"dataset_near_duplicates_{a.name}.csv", index=False)

    if a.truncation:
        from src.semantic_matcher import SbertEncoder
        enc = SbertEncoder()
        rows = []
        for col, doc in ((a.resume_col, "resume"), (a.jd_col, "jd")):
            uniq = df[col].dropna().astype(str).drop_duplicates()
            lens = uniq.map(enc.token_length)
            rows.append({"doc": doc, "n_unique": len(uniq), "median_tokens": lens.median(),
                         "p90_tokens": lens.quantile(0.9), "max_seq_length": enc.max_seq_length,
                         "share_truncated": float((lens > enc.max_seq_length).mean())})
        pd.DataFrame(rows).to_csv(out / f"dataset_truncation_{a.name}.csv", index=False)

    for k, v in audit.items():
        print(f"{k:45s} {v}")


if __name__ == "__main__":
    main()
