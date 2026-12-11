"""Run the full, pre-specified analysis on the adjudicated annotation set.

Usage (after Phases 3–8):
    python scripts/run_experiments.py \\
        --pairs data/annotations/adjudicated_pairs.csv \\
        --background data/interim/background_corpus.csv

Required columns in --pairs: pair_id, jd_id, resume_id, jd_text, resume_text,
grade (adjudicated 0/1/2). --background: column `text` holding resumes and JDs
that are NOT in the annotated set (used only to estimate TF-IDF IDF).

Every output goes to results/ (tables, figures, metrics) and models/, together
with a run manifest recording configuration and package versions.

--test-mode uses the lexical fallback encoder, writes to a temporary directory
only, and stamps every file as a test run. It exists to check that the code
runs end to end; its numbers are meaningless and must never be reported.
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from datetime import datetime
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import config, visualization as viz  # noqa: E402
from src import statistical_analysis as sa  # noqa: E402
from src.data_audit import audit_pairs, text_id  # noqa: E402
from src.explainability import global_importance_by_fold, shap_rank_stability  # noqa: E402
from src.models import (FEATURE_SETS, compare_feature_sets, delta_auc_cluster_ci,  # noqa: E402
                        evaluate_weighting_schemes, fit_final_model, grouped_oof_predictions, save_bundle)
from src.pipeline import batch_features  # noqa: E402
from src.tfidf_matcher import TfidfMatcher  # noqa: E402

LABEL_DEFINITION = "adjudicated blinded human relevance grade == 2 (strong match) vs 0/1"
REQUIRED = ["pair_id", "jd_id", "resume_id", "jd_text", "resume_text", "grade"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--background", required=True)
    ap.add_argument("--test-mode", action="store_true")
    args = ap.parse_args()

    if args.test_mode:
        out = Path(tempfile.mkdtemp(prefix="TEST_RUN_NOT_RESULTS_"))
        tables, figures, metrics, models_dir, processed = (out / d for d in
                                                           ("tables", "figures", "metrics", "models", "processed"))
        for d in (tables, figures, metrics, models_dir, processed):
            d.mkdir(parents=True)
        print(f"TEST MODE — outputs in {out} are NOT research results.")
    else:
        tables, figures, metrics = config.TABLES_DIR, config.FIGURES_DIR, config.METRICS_DIR
        models_dir, processed = config.MODELS_DIR, config.PROCESSED_DIR

    pairs = pd.read_csv(args.pairs)
    missing = [c for c in REQUIRED if c not in pairs.columns]
    if missing:
        sys.exit(f"--pairs is missing columns {missing}")
    pairs = pairs.dropna(subset=["jd_text", "resume_text", "grade"]).reset_index(drop=True)
    pairs["grade"] = pairs["grade"].astype(int)
    pairs["y"] = (pairs["grade"] == 2).astype(int)

    # ---- audit of the annotated set, and background/annotated overlap check
    audit = audit_pairs(pairs, "resume_text", "jd_text", "grade")
    audit["resumes_used_more_than_once"] = int(pairs["resume_id"].duplicated().sum())
    pd.DataFrame([audit]).to_csv(tables / "annotated_set_audit.csv", index=False)
    background = pd.read_csv(args.background)["text"].dropna().astype(str)
    annotated_ids = set(pairs["resume_text"].map(text_id)) | set(pairs["jd_text"].map(text_id))
    overlap = background.map(text_id).isin(annotated_ids).sum()
    if overlap and not args.test_mode:
        sys.exit(f"{overlap} background documents also appear in the annotated set; remove them (leakage).")

    # ---- encoder and TF-IDF
    if args.test_mode:
        from src.semantic_matcher import LexicalFallbackEncoder
        encoder = LexicalFallbackEncoder()
    else:
        from src.semantic_matcher import SbertEncoder
        encoder = SbertEncoder()
        lengths = pd.DataFrame({
            "doc": ["resume"] * len(pairs) + ["jd"] * len(pairs),
            "tokens": [encoder.token_length(t) for t in pairs["resume_text"]] +
                      [encoder.token_length(t) for t in pairs["jd_text"]]})
        lengths.groupby("doc")["tokens"].describe().assign(
            share_truncated=lengths.groupby("doc")["tokens"].apply(lambda s: (s > encoder.max_seq_length).mean())
        ).to_csv(tables / "truncation_audit.csv")
    tfidf = TfidfMatcher().fit(background.tolist())
    tfidf.save(models_dir / "tfidf_background.joblib")

    # ---- features
    feats = batch_features(pairs, "resume_text", "jd_text", encoder, tfidf, "resume_id", "jd_id",
                           allow_fallback=args.test_mode, test_stand_in=args.test_mode)
    df = pd.concat([pairs[["pair_id", "jd_id", "resume_id", "grade", "y"]], feats], axis=1)
    df.to_csv(processed / "pair_features.csv", index=False)

    key_feats = ["skill_coverage", "required_skill_coverage", "tfidf_sim", "sbert_doc_trunc",
                 "sbert_doc_chunked", "req_sim_weighted", "exp_meets", "edu_meets"]
    sa.descriptive_table(df, key_feats, "grade").to_csv(tables / "descriptives_by_grade.csv", index=False)
    viz.label_distribution(df, "grade", figures)
    viz.feature_by_label(df, ["tfidf_sim", "sbert_doc_trunc", "req_sim_weighted"], "grade", figures)
    viz.correlation_matrix(df, FEATURE_SETS["M4_full"], figures)

    # ---- confirmatory hypotheses (family for Holm correction)
    # Frozen plan (paper/00_research_design.md §4):
    #   H1 requirement-level semantic similarity ~ relevance      GEE, OR per SD
    #   H2 requirement-level vs whole-document SBERT agreement    paired cluster bootstrap, Δ within-JD ρ
    #   H3 semantic block adds held-out discrimination (M3 vs M1) cluster bootstrap ΔAUC
    #   H4 critical (required) skill coverage ~ relevance         GEE, OR per SD (+ permutation, Cliff's δ)
    #   H5 meeting stated experience requirement ~ relevance      CMH by JD (+ Breslow–Day)
    exp_stated = df[df.exp_requirement_stated == 1]
    tests = [
        sa.gee_logistic(df, "y", ["req_sim_weighted"], "jd_id", "H1"),
        sa.paired_score_comparison(df, "req_sim_weighted", "sbert_doc_trunc", "grade", "jd_id", hypothesis="H2"),
        sa.gee_logistic(df, "y", ["required_skill_coverage"], "jd_id", "H4"),
        sa.cmh_test(exp_stated, "exp_meets", "y", "jd_id", "H5"),
    ]
    model_metrics, oof = compare_feature_sets(df, "y", "jd_id", kinds=("lr",))
    rf_metrics, rf_oof = compare_feature_sets(df, "y", "jd_id", kinds=("rf",),
                                              feature_sets={"M4_full": FEATURE_SETS["M4_full"]})
    model_metrics = pd.concat([model_metrics, rf_metrics], ignore_index=True)
    oof = oof.join(rf_oof)
    h3 = delta_auc_cluster_ci(df, "y", "jd_id", oof["M3_plus_req_sbert_lr"], oof["M1_keyword_tfidf_lr"])
    tests.append(sa.TestResult("H3", "AUC(M3) = AUC(M1)", "AUC(M3) != AUC(M1)",
                               "paired JD-cluster bootstrap on ΔAUC (out-of-fold)", "JDs independent",
                               h3["delta_auc"], h3["p_boot"], "ΔAUC", h3["delta_auc"], h3["ci_low"],
                               h3["ci_high"], int(len(df)), int(df.jd_id.nunique())))
    tests = sa.holm_adjust(tests)
    h4_perm = sa.within_group_permutation_test(df, "required_skill_coverage", "y", "jd_id",
                                               hypothesis="H4-robustness (within-JD permutation)")
    h4_perm.notes = "Cliff's delta (descriptive, not cluster-aware) = %.3f" % sa.cliffs_delta(
        df.loc[df.y == 1, "required_skill_coverage"], df.loc[df.y == 0, "required_skill_coverage"])
    oof_scores = df[["jd_id", "grade"]].assign(m3=oof["M3_plus_req_sbert_lr"], m1=oof["M1_keyword_tfidf_lr"])
    robustness = [
        h4_perm,
        sa.paired_score_comparison(df, "req_sim_weighted", "sbert_doc_chunked", "grade", "jd_id",
                                   hypothesis="H2-secondary (vs chunked whole-document)"),
        sa.paired_score_comparison(oof_scores, "m3", "m1", "grade", "jd_id", metric="ndcg",
                                   hypothesis="H3-secondary (ΔnDCG@5, M3 vs M1)"),
    ]
    sa.results_table(tests).to_csv(tables / "hypothesis_tests.csv", index=False)
    sa.results_table(robustness).to_csv(tables / "robustness_tests.csv", index=False)

    # ---- model comparison outputs
    model_metrics.to_csv(tables / "model_comparison.csv", index=False)
    oof.assign(pair_id=df.pair_id, jd_id=df.jd_id, y=df.y).to_csv(processed / "oof_predictions.csv", index=False)
    deltas = []
    for a, b in [("M1_keyword_tfidf_lr", "M0_keyword_lr"), ("M2_plus_doc_sbert_lr", "M1_keyword_tfidf_lr"),
                 ("M3_plus_req_sbert_lr", "M1_keyword_tfidf_lr"), ("M3_plus_req_sbert_lr", "M2_plus_doc_sbert_lr"),
                 ("M4_full_lr", "M3_plus_req_sbert_lr"), ("M4_full_rf", "M4_full_lr")]:
        if a in oof and b in oof:
            deltas.append({"model_a": a, "model_b": b, **delta_auc_cluster_ci(df, "y", "jd_id", oof[a], oof[b])})
    pd.DataFrame(deltas).to_csv(tables / "delta_auc.csv", index=False)
    viz.roc_pr_curves(df.y, {k: oof[k] for k in oof.columns}, figures)
    viz.model_comparison(model_metrics, "roc_auc", figures)
    m4 = grouped_oof_predictions(df, FEATURE_SETS["M4_full"], "y", "jd_id")
    viz.confusion(df.y, (m4["prob"] >= m4["threshold"]).astype(int), figures)
    viz.reliability(df.y, m4["prob"], figures)

    # ---- weighting experiment
    evaluate_weighting_schemes(df, "y", "jd_id", graded_label="grade").to_csv(
        tables / "weighting_schemes.csv", index=False)

    # ---- final model + SHAP stability across folds
    feats_m4 = FEATURE_SETS["M4_full"]
    bundle = fit_final_model(df, feats_m4, "y", "lr", LABEL_DEFINITION, encoder.name)
    save_bundle(bundle, models_dir / "relevance_lr_bundle.joblib")
    fold_bundles, test_rows = [], []
    for fold in sorted(m4["fold"].dropna().unique()):
        tr, te = df[m4["fold"] != fold], df[m4["fold"] == fold]
        fold_bundles.append(fit_final_model(tr, feats_m4, "y", "lr"))
        test_rows.append(te)
    imp = global_importance_by_fold(fold_bundles, df[feats_m4])
    stability = shap_rank_stability(imp)
    imp.assign(mean_abs_shap=imp.mean(axis=1)).sort_values("mean_abs_shap", ascending=False).to_csv(
        tables / "shap_global_by_fold.csv")
    viz.shap_bar(imp.mean(axis=1), figures)

    manifest = {
        "run_at": datetime.now().isoformat(timespec="seconds"),
        "test_mode": args.test_mode,
        "label_definition": LABEL_DEFINITION,
        "n_pairs": int(len(df)), "n_jds": int(df.jd_id.nunique()), "positives": int(df.y.sum()),
        "encoder": encoder.name, "tfidf_mode": tfidf.mode, "background_docs": int(len(background)),
        "shap_rank_stability_mean_spearman": stability,
        "config": {k: getattr(config, k) for k in dir(config) if k.isupper() and not k.endswith("DIR")
                   and k not in {"ROOT", "SKILLS_FILE"}},
        "packages": {p: version(p) for p in ("numpy", "pandas", "scikit-learn", "scipy", "statsmodels")},
    }
    (metrics / "run_manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    print(f"Done. {len(df)} pairs, {df.jd_id.nunique()} JDs. Tables in {tables}")


if __name__ == "__main__":
    main()
