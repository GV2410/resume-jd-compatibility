"""RQ1: evaluate skill, experience and degree extraction against the gold set.

Gold file (data/annotations/gold_extraction.csv), one row per document:
    doc_id, doc_type (resume|jd), text, gold_skills (';'-separated canonical names),
    gold_years (resumes; blank if unknown), gold_degree_level (0-4)

    python scripts/evaluate_extraction.py --gold data/annotations/gold_extraction.csv

Outputs: results/tables/extraction_scores.csv, extraction_errors.csv,
experience_degree_scores.csv.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import config  # noqa: E402
from src.evaluation import error_analysis, extraction_scores  # noqa: E402
from src.jd_parser import parse_jd  # noqa: E402
from src.profiles import build_resume_profile  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", required=True)
    gold = pd.read_csv(ap.parse_args().gold)
    preds, golds, years, degrees = [], [], [], []
    for r in gold.itertuples():
        g = {s.strip() for s in str(r.gold_skills).split(";") if s.strip() and s.strip().lower() != "nan"}
        if r.doc_type == "resume":
            p = build_resume_profile(r.text)
            pred = set(p.skills.skills)
            if pd.notna(getattr(r, "gold_years", np.nan)):
                years.append((r.gold_years, p.experience.years))
            if pd.notna(getattr(r, "gold_degree_level", np.nan)):
                degrees.append((int(r.gold_degree_level), p.degree_level))
        else:
            pred = set(parse_jd(r.text).skill_importance)
        preds.append(pred)
        golds.append(g)
    out = config.TABLES_DIR
    rows = []
    for dt in ("resume", "jd"):
        idx = [i for i, t in enumerate(gold.doc_type) if t == dt]
        if idx:
            rows.append(extraction_scores([golds[i] for i in idx], [preds[i] for i in idx]).assign(doc_type=dt))
    pd.concat(rows).to_csv(out / "extraction_scores.csv", index=False)
    error_analysis(golds, preds, gold.doc_id.tolist()).to_csv(out / "extraction_errors.csv", index=False)
    yd = [(g, p) for g, p in years if p is not None]
    summary = {"n_years": len(years), "n_years_not_extracted": len(years) - len(yd),
               "years_mae": float(np.mean([abs(g - p) for g, p in yd])) if yd else np.nan,
               "n_degree": len(degrees),
               "degree_accuracy": float(np.mean([g == p for g, p in degrees])) if degrees else np.nan}
    pd.DataFrame([summary]).to_csv(out / "experience_degree_scores.csv", index=False)
    print(pd.concat(rows).to_string())
    print(summary)


if __name__ == "__main__":
    main()
