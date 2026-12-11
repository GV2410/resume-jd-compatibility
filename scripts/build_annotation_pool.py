"""Phase 3: build the pair pool and blinded annotation sheets.

Default source: lang-uk Djinni recruitment datasets (English), MIT licence:
    lang-uk/recruitment-dataset-job-descriptions-english
    lang-uk/recruitment-dataset-candidate-profiles-english
Column names are checked at runtime; run with --inspect first to see them and
pass --jd-text-col / --cv-text-col / --family-col if they differ.

    python scripts/build_annotation_pool.py --inspect
    python scripts/build_annotation_pool.py --families "Data Analyst,Data Science,Python" \\
        --n-jds 60 --per-jd 8

Outputs (data/annotations/, data/interim/):
    pair_sheet_A1.csv, pair_sheet_A2.csv   blinded sheets for each annotator
    requirement_sheet.csv                  per-requirement Met/Partial/Unmet sheet
    key.csv                                pair -> ids, sampling source (keep from annotators)
    pool_jds.csv, pool_resumes.csv         sampled documents
    background_corpus.csv                  unused documents for TF-IDF IDF (no overlap)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import config  # noqa: E402
from src.data_audit import text_id  # noqa: E402
from src.sampling import annotation_sheets, pooled_pairs  # noqa: E402

JD_REPO = "lang-uk/recruitment-dataset-job-descriptions-english"
CV_REPO = "lang-uk/recruitment-dataset-candidate-profiles-english"


def load(repo):
    from datasets import load_dataset
    ds = load_dataset(repo)
    return pd.concat([ds[s].to_pandas() for s in ds], ignore_index=True)


def pick(df, preferred, name):
    for c in preferred:
        if c in df.columns:
            return c
    sys.exit(f"Could not find the {name} column. Available: {list(df.columns)}. Pass it explicitly.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inspect", action="store_true")
    ap.add_argument("--families", default="", help="comma-separated role families (primary keyword values)")
    ap.add_argument("--n-jds", type=int, default=60)
    ap.add_argument("--per-jd", type=int, default=8)
    ap.add_argument("--jd-text-col")
    ap.add_argument("--cv-text-col")
    ap.add_argument("--family-col")
    ap.add_argument("--min-words", type=int, default=60)
    ap.add_argument("--no-semantic", action="store_true", help="skip the SBERT candidate source")
    ap.add_argument("--background-size", type=int, default=3000)
    a = ap.parse_args()

    jds, cvs = load(JD_REPO), load(CV_REPO)
    if a.inspect:
        for name, d in (("JDs", jds), ("CVs", cvs)):
            print(f"\n{name}: {len(d):,} rows\n{d.dtypes}\n{d.head(2).T}")
        return

    jd_col = a.jd_text_col or pick(jds, ["Long Description", "description", "text"], "JD text")
    cv_col = a.cv_text_col or pick(cvs, ["CV", "cv", "Moreinfo", "text"], "CV text")
    fam_jd = a.family_col or pick(jds, ["Primary Keyword", "primary_keyword"], "role family")
    fam_cv = a.family_col or pick(cvs, ["Primary Keyword", "primary_keyword"], "role family")

    jds = jds.dropna(subset=[jd_col]).drop_duplicates(subset=[jd_col])
    cvs = cvs.dropna(subset=[cv_col]).drop_duplicates(subset=[cv_col])
    jds = jds[jds[jd_col].str.split().str.len() >= a.min_words]
    cvs = cvs[cvs[cv_col].str.split().str.len() >= a.min_words]
    if a.families:
        fams = [f.strip() for f in a.families.split(",")]
        jds, cvs = jds[jds[fam_jd].isin(fams)], cvs[cvs[fam_cv].isin(fams)]

    # Stratify JDs across families; draw resumes from the same families so
    # that strong, partial and weak matches all occur.
    jd_s = (jds.groupby(fam_jd, group_keys=False)
               .apply(lambda g: g.sample(min(len(g), max(1, a.n_jds // jds[fam_jd].nunique())),
                                         random_state=config.RANDOM_SEED)))
    jd_s = jd_s.head(a.n_jds)
    n_cv = min(len(cvs), a.n_jds * a.per_jd * 4)
    cv_s = cvs.sample(n_cv, random_state=config.RANDOM_SEED)

    jd_tab = pd.DataFrame({"jd_id": [f"J{i:04d}" for i in range(len(jd_s))], "jd_text": jd_s[jd_col].values,
                           "family": jd_s[fam_jd].values})
    cv_tab = pd.DataFrame({"resume_id": [f"R{i:05d}" for i in range(len(cv_s))],
                           "resume_text": cv_s[cv_col].values, "family": cv_s[fam_cv].values})

    encoder = None
    if not a.no_semantic:
        from src.semantic_matcher import SbertEncoder
        encoder = SbertEncoder()
    pairs = pooled_pairs(jd_tab, cv_tab, per_jd=a.per_jd, encoder=encoder)
    sheets = annotation_sheets(pairs, jd_tab, cv_tab)

    config.ANNOTATION_DIR.mkdir(parents=True, exist_ok=True)
    for name, s in sheets.items():
        s.to_csv(config.ANNOTATION_DIR / f"{name}.csv", index=False)
    config.INTERIM_DIR.mkdir(parents=True, exist_ok=True)
    jd_tab.to_csv(config.INTERIM_DIR / "pool_jds.csv", index=False)
    cv_tab.to_csv(config.INTERIM_DIR / "pool_resumes.csv", index=False)

    # Background corpus: documents never shown to annotators.
    used = set(jd_tab.jd_text.map(text_id)) | set(cv_tab.resume_text.map(text_id))
    bg = pd.concat([jds[jd_col], cvs[cv_col]]).astype(str)
    bg = bg[~bg.map(text_id).isin(used)].sample(min(a.background_size, len(bg)), random_state=config.RANDOM_SEED)
    pd.DataFrame({"text": bg.values}).to_csv(config.INTERIM_DIR / "background_corpus.csv", index=False)
    print(f"{len(pairs)} pairs over {pairs.jd_id.nunique()} JDs; sheets written to {config.ANNOTATION_DIR}")
    print(pairs.source.value_counts().to_string())


if __name__ == "__main__":
    main()
