"""Study 1: do compatibility scores agree with human vacancy rankings?

Implements paper/00_research_design.md (Study 1) exactly. Run after
scripts/prepare_vanetik.py and scripts/fetch_minilm.py:

    python scripts/run_study1.py

Every number in the paper's Study 1 results comes from the files this script
writes to results/ (tables, figures, metrics/study1_summary.json).
"""
from __future__ import annotations

import json
import platform
import sys
import time
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import ndcg_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import config, models  # noqa: E402
from src import statistical_analysis as sa  # noqa: E402
from src import visualization as viz  # noqa: E402
from src.explainability import linear_contributions, shap_rank_stability  # noqa: E402
from src.feature_engineering import combine_components  # noqa: E402
from src.jd_parser import parse_jd  # noqa: E402
from src.pipeline import batch_features  # noqa: E402
from src.profiles import build_resume_profile  # noqa: E402
from src.semantic_matcher import OnnxMiniLMEncoder  # noqa: E402
from src.tfidf_matcher import TfidfMatcher, bm25_scores, char_ngram_similarity  # noqa: E402

REF_DATE = date(2023, 6, 1)   # CVs collected before the paper's June 2023 submission
RNG_SEED = config.RANDOM_SEED
B = config.N_BOOTSTRAP
T, M = config.TABLES_DIR, config.METRICS_DIR

SCORERS = [  # id, column, label, family  (pre-specified in the research design)
    ("S1", "skill_coverage", "Skill coverage", "keyword"),
    ("S2", "required_skill_coverage", "Required-skill coverage", "keyword"),
    ("S3", "important_keyword_coverage", "Key-term coverage", "keyword"),
    ("S4", "tfidf_sim", "TF-IDF cosine (word 1-2-gram)", "lexical"),
    ("S5", "bm25", "BM25", "lexical"),
    ("S6", "char_ngram_sim", "Char 3-5-gram TF-IDF cosine", "lexical"),
    ("S7", "sbert_doc_trunc", "SBERT whole-doc (truncated)", "semantic, whole-document"),
    ("S8", "sbert_doc_chunked", "SBERT whole-doc (chunked)", "semantic, whole-document"),
    ("S9", "req_sim_mean", "SBERT requirement-level (mean)", "semantic, requirement-level"),
    ("S10", "req_sim_weighted", "SBERT requirement-level (weighted)", "semantic, requirement-level"),
    ("S11", "equal_indicator", "Equal-weight indicator", "combined"),
    ("S12", "expert_indicator", "Expert-weight indicator", "combined"),
]


# ------------------------------------------------------------------ metrics

def per_cv_spearman(df: pd.DataFrame, score: str, rel: str = "rel") -> pd.Series:
    """Within-CV Spearman ρ per CV. A score that is constant within a CV gives
    no ordering and counts as ρ = 0 (the expectation for a random ordering);
    CVs with fewer than 3 non-missing scores are NaN (excluded)."""
    out = {}
    for cv, g in df.groupby("cv_id"):
        g = g[[score, rel]].dropna()
        if len(g) < 3 or g[rel].nunique() < 2:
            out[cv] = np.nan
        elif g[score].nunique() < 2:
            out[cv] = 0.0
        else:
            out[cv] = spearmanr(g[score], g[rel]).statistic
    return pd.Series(out, name=score)


def per_cv_ndcg(df: pd.DataFrame, score: str, gain: str = "gain", k: int = 3) -> pd.Series:
    out = {}
    for cv, g in df.groupby("cv_id"):
        s = g[score].fillna(g[score].min() - 1 if g[score].notna().any() else 0)
        out[cv] = ndcg_score([g[gain].to_numpy()], [s.to_numpy()], k=k)
    return pd.Series(out, name=score)


def per_cv_top1(df: pd.DataFrame, score: str) -> pd.Series:
    """Share of the scorer's top-scored vacancies (ties shared) that humans ranked first."""
    out = {}
    for cv, g in df.groupby("cv_id"):
        g = g.dropna(subset=[score])
        top = g[g[score] == g[score].max()]
        out[cv] = float((top["consensus_rank"] == 1).mean()) if len(top) else np.nan
    return pd.Series(out, name=score)


def boot_mean(values: pd.Series, n_boot: int = B, seed: int = RNG_SEED):
    v = values.dropna().to_numpy()
    rng = np.random.default_rng(seed)
    boots = np.array([rng.choice(v, len(v), replace=True).mean() for _ in range(n_boot)])
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return float(v.mean()), float(lo), float(hi), int(len(v))


def paired_test(a: pd.Series, b: pd.Series, hyp: str, name_a: str, name_b: str,
                n_boot: int = B, seed: int = RNG_SEED) -> sa.TestResult:
    """Paired bootstrap over CVs for the difference in mean within-CV ρ."""
    d = (a - b).dropna()
    rng = np.random.default_rng(seed)
    boots = np.array([rng.choice(d.to_numpy(), len(d), replace=True).mean() for _ in range(n_boot)])
    lo, hi = np.quantile(boots, [0.025, 0.975])
    p = float(min(1.0, 2 * min((boots <= 0).mean(), (boots >= 0).mean())))
    p = max(p, 1.0 / n_boot)   # resolution limit of the bootstrap p-value
    return sa.TestResult(hyp, f"mean ρ({name_a}) = mean ρ({name_b})", "means differ",
                         "paired percentile bootstrap over CVs (2,000 resamples), two-sided",
                         "CVs independent; results conditional on the 5 vacancies",
                         float(d.mean()), p, "Δ mean within-CV Spearman ρ", float(d.mean()),
                         float(lo), float(hi), int(len(d) * 5), int(len(d)))


# ------------------------------------------------------------------ supervised

def fold_of_cv(cv_ids, n_splits=5, seed=RNG_SEED) -> dict:
    ids = np.array(sorted(set(cv_ids)))
    perm = np.random.default_rng(seed).permutation(ids)
    return {cv: i % n_splits for i, cv in enumerate(perm)}


def oof_predictions(df, feats, kind, scheme: str) -> np.ndarray:
    """Out-of-fold P(top2) under a split scheme:
    'random'  : 5-fold over pairs, ignoring CV and vacancy (the naive practice)
    'cv'      : CV-grouped 5-fold (same CV never in train and test)
    'double'  : CV-grouped folds AND leave-one-vacancy-out (neither the CV nor the
                vacancy of a test pair was seen in training) — the pre-specified scheme
    """
    y = df["top2"].to_numpy()
    X = df[feats]
    p = np.full(len(df), np.nan)
    if scheme == "random":
        idx = np.random.default_rng(RNG_SEED).permutation(len(df))
        folds = np.empty(len(df), int)
        folds[idx] = np.arange(len(df)) % 5
        for f in range(5):
            tr, te = folds != f, folds == f
            p[te] = models.make_model(kind).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        return p
    fmap = fold_of_cv(df["cv_id"])
    cvf = df["cv_id"].map(fmap).to_numpy()
    vacs = df["vac_idx"].to_numpy()
    for f in range(5):
        if scheme == "cv":
            tr, te = cvf != f, cvf == f
            p[te] = models.make_model(kind).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
            continue
        for v in np.unique(vacs):
            tr = (cvf != f) & (vacs != v)
            te = (cvf == f) & (vacs == v)
            p[te] = models.make_model(kind).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return p


# ------------------------------------------------------------------ main

def main():
    t0 = time.time()
    pairs = pd.read_csv(config.PROCESSED_DIR / "vanetik_pairs.csv")
    cvs = pd.read_csv(config.INTERIM_DIR / "vanetik_cvs.csv")
    vac = pd.read_csv(config.INTERIM_DIR / "vanetik_vacancies.csv")
    cv_text = cvs.set_index("cv_id")["text"]
    vac_text = vac.set_index("vac_idx")["text"]
    titles = vac.set_index("vac_idx")["title"].to_dict()
    pairs["resume_text"] = pairs["cv_id"].map(cv_text)
    pairs["jd_text"] = pairs["vac_idx"].map(vac_text)
    pairs["rel"] = -pairs["mean_rank"]
    pairs["rel_alt"] = -pairs["alt_mean_rank"]
    pairs["gain"] = 6 - pairs["mean_rank"]

    encoder = OnnxMiniLMEncoder()
    corpus = cvs["text"].tolist() + vac["text"].tolist()          # collection statistics only
    tfidf = TfidfMatcher(min_df=2).fit(corpus)
    tfidf.save(config.MODELS_DIR / "study1_tfidf.joblib")   # research artefact, not loaded by the app

    # ---------------- diagnostics
    tok_cv = np.array([encoder.token_length(t) for t in cvs["text"]])
    tok_vac = np.array([encoder.token_length(t) for t in vac["text"]])
    profiles = {cv: build_resume_profile(cv_text[cv], reference_date=REF_DATE) for cv in cvs["cv_id"]}
    jds = {v: parse_jd(vac_text[v]) for v in vac["vac_idx"]}
    diag = {
        "cv_tokens_median": float(np.median(tok_cv)), "cv_tokens_max": int(tok_cv.max()),
        "cv_share_over_256": float(np.mean(tok_cv > 256)),
        "vacancy_tokens": tok_vac.tolist(), "vacancy_share_over_256": float(np.mean(tok_vac > 256)),
        "cv_share_experience_section_found": float(np.mean(["experience" in p.sections for p in profiles.values()])),
        "cv_share_education_section_found": float(np.mean(["education" in p.sections for p in profiles.values()])),
        "cv_share_skills_section_found": float(np.mean(["skills" in p.sections for p in profiles.values()])),
        "cv_median_skills_extracted": float(np.median([len(p.skills.skills) for p in profiles.values()])),
        "cv_share_experience_estimated": float(np.mean([p.experience.years is not None for p in profiles.values()])),
        "vacancy_requirement_units": [len(jds[v].requirements) for v in sorted(jds)],
        "vacancy_n_skills": [len(jds[v].skill_importance) for v in sorted(jds)],
        "vacancy_n_required_skills": [sum(i == "required" for i in jds[v].skill_importance.values()) for v in sorted(jds)],
        "vacancy_min_years": [jds[v].min_years for v in sorted(jds)],
        "vacancy_degree_level": [jds[v].degree_level for v in sorted(jds)],
    }
    viz.token_length_hist({"CVs": tok_cv, "Vacancies": tok_vac}, 256)
    viz.vacancy_rank_plot(pairs, titles)

    # ---------------- features (identical code path to the app)
    feats = batch_features(pairs, "resume_text", "jd_text", encoder, tfidf,
                           resume_id_col="cv_id", jd_id_col="vac_idx", reference_date=REF_DATE)
    df = pd.concat([pairs, feats], axis=1)
    char = char_ngram_similarity(cvs["text"].tolist(), vac["text"].tolist(), corpus)
    cv_pos = {cv: i for i, cv in enumerate(cvs["cv_id"])}
    df["char_ngram_sim"] = [char[cv_pos[c], v - 1] for c, v in zip(df.cv_id, df.vac_idx)]
    bm = {cv: bm25_scores(cv_text[cv], vac["text"].tolist()) for cv in df.cv_id.unique()}
    df["bm25"] = [bm[c][v - 1] for c, v in zip(df.cv_id, df.vac_idx)]
    comps = df[models.COMPONENT_COLUMNS].rename(columns=lambda c: c.replace("comp_", ""))
    dicts = comps.apply(lambda r: {k: (None if pd.isna(x) else x) for k, x in r.items()}, axis=1)
    df["equal_indicator"] = dicts.map(lambda d: combine_components(d, "equal")).astype(float)
    df["expert_indicator"] = dicts.map(lambda d: combine_components(d, "expert")).astype(float)
    # Vacancy prior (leave-one-CV-out): no CV content is used.
    tot = df.groupby("vac_idx")["mean_rank"].agg(["sum", "count"])
    df["vacancy_prior"] = [-(tot.loc[v, "sum"] - r) / (tot.loc[v, "count"] - 1)
                           for v, r in zip(df.vac_idx, df.mean_rank)]
    df.drop(columns=["resume_text", "jd_text"]).to_csv(config.PROCESSED_DIR / "study1_pair_features.csv", index=False)

    # ---------------- human ceiling
    ceil = pd.Series({cv: spearmanr(-g.a1_rank, -g.a2_rank).statistic for cv, g in df.groupby("cv_id")})
    ceil_est = boot_mean(ceil)

    # ---------------- scorer agreement (primary + secondary + per annotator + sensitivity)
    all_scorers = SCORERS + [("C1", "vacancy_prior", "Vacancy prior (LOO, no CV content)", "control")]
    rho, rows = {}, []
    for sid, col, label, fam in all_scorers:
        rho[col] = per_cv_spearman(df, col)
        est = boot_mean(rho[col])
        nd = boot_mean(per_cv_ndcg(df, col))
        t1 = boot_mean(per_cv_top1(df, col))
        a1 = per_cv_spearman(df.assign(r1=-df.a1_rank), col, "r1").mean()
        a2 = per_cv_spearman(df.assign(r2=-df.a2_rank), col, "r2").mean()
        alt = per_cv_spearman(df, col, "rel_alt")
        rows.append({"id": sid, "score": col, "label": label, "family": fam,
                     "rho": est[0], "rho_lo": est[1], "rho_hi": est[2], "n_cv": est[3],
                     "ndcg3": nd[0], "ndcg3_lo": nd[1], "ndcg3_hi": nd[2],
                     "top1": t1[0], "top1_lo": t1[1], "top1_hi": t1[2],
                     "rho_vs_annotator1": a1, "rho_vs_annotator2": a2,
                     "rho_alt_interpretation": alt.mean(), "n_cv_alt": int(alt.notna().sum())})
    agree = pd.DataFrame(rows)
    agree.to_csv(T / "study1_scorer_agreement.csv", index=False)

    # ---------------- confirmatory tests (Holm family of 4)
    tests = [
        paired_test(rho["req_sim_weighted"], rho["sbert_doc_trunc"], "H2a", "S10", "S7"),
        paired_test(rho["req_sim_weighted"], rho["tfidf_sim"], "H2b", "S10", "S4"),
        paired_test(rho["sbert_doc_chunked"], rho["sbert_doc_trunc"], "H2c", "S8", "S7"),
        paired_test(rho["req_sim_weighted"], rho["vacancy_prior"], "H2d", "S10", "vacancy prior"),
    ]
    sa.holm_adjust(tests)
    sa.results_table(tests).to_csv(T / "study1_confirmatory_tests.csv", index=False)
    # Exploratory: every scorer vs the vacancy prior (unadjusted, labelled exploratory).
    expl = [paired_test(rho[c], rho["vacancy_prior"], f"explore_{sid}_vs_prior", sid, "prior")
            for sid, c, *_ in SCORERS]
    sa.results_table(expl).to_csv(T / "study1_exploratory_vs_prior.csv", index=False)

    # ---------------- RQ3 exploratory associations (GEE clustered by CV)
    gee_rows = []
    for col in ["skill_coverage", "tfidf_sim", "char_ngram_sim", "sbert_doc_trunc", "req_sim_weighted"]:
        r = sa.gee_logistic(df, "top2", [col], "cv_id", hypothesis=f"RQ3 {col}")
        gee_rows.append(r.as_row())
    pd.DataFrame(gee_rows).to_csv(T / "study1_gee_associations.csv", index=False)

    # ---------------- supervised (RQ4, exploratory) + leakage demonstration
    sup_rows, oof_store = [], {}
    for name, fs in models.FEATURE_SETS.items():
        for kind in ("lr", "rf"):
            p = oof_predictions(df, fs, kind, "double")
            key = f"{name}_{kind}"
            oof_store[key] = p
            r = per_cv_spearman(df.assign(p=p), "p")
            est = boot_mean(r)
            sup_rows.append({"model": key, "scheme": "double", "rho": est[0], "rho_lo": est[1],
                             "rho_hi": est[2], "auc_top2": roc_auc_score(df.top2, p)})
    leak_rows = []
    for scheme in ("random", "cv", "double"):
        p = oof_predictions(df, models.FEATURE_SETS["M4_full"], "lr", scheme)
        est = boot_mean(per_cv_spearman(df.assign(p=p), "p"))
        leak_rows.append({"model": "M4_full_lr", "scheme": scheme, "rho": est[0], "rho_lo": est[1],
                          "rho_hi": est[2], "auc_top2": roc_auc_score(df.top2, p)})
    pd.DataFrame(sup_rows).to_csv(T / "study1_supervised_models.csv", index=False)
    pd.DataFrame(leak_rows).to_csv(T / "study1_split_scheme_comparison.csv", index=False)

    # ---------------- deployed model (pre-specified: M4_full LR on all pairs) + SHAP
    fs = models.FEATURE_SETS["M4_full"]
    bundle = models.fit_final_model(
        df, fs, "top2", "lr",
        label_definition=("1 if the two annotators' mean rank places the vacancy in the top two of five "
                          "for the CV (Vanetik & Kogan 2023 data; 5 software-developer vacancies)"),
        semantic_encoder=encoder.name)
    bundle["training_data"] = "Study 1: 150 human-ranked CV–vacancy pairs (30 CVs x 5 vacancies)"
    m4 = next(r for r in sup_rows if r["model"] == "M4_full_lr")
    bundle["heldout_evaluation"] = {"scheme": "doubly held-out (CV fold x leave-one-vacancy-out)",
                                    "within_cv_rho": m4["rho"], "auc_top2": m4["auc_top2"]}
    # Deployment gate (decision_log D5): never deploy a model that fails held-out validation.
    bundle["validated_for_deployment"] = bool(m4["auc_top2"] > 0.5 and m4["rho_lo"] > 0)
    models.save_bundle(bundle, config.MODELS_DIR / "study1_m4_lr_bundle.joblib")
    contrib_rows = []
    for _, r in df.iterrows():
        _, c = linear_contributions(bundle, r.to_dict())
        contrib_rows.append(c.set_index("feature")["contribution"])
    contrib = pd.DataFrame(contrib_rows).reset_index(drop=True)[fs]
    imp = contrib.abs().mean().sort_values(ascending=False)
    imp.rename("mean_abs_shap").to_csv(T / "study1_shap_global.csv")
    fmap = fold_of_cv(df["cv_id"])
    fold_imps = []
    for f in range(5):
        tr = df[df.cv_id.map(fmap) != f]
        b = models.fit_final_model(tr, fs, "top2", "lr")
        rows_f = [linear_contributions(b, r.to_dict())[1].set_index("feature")["contribution"].abs()
                  for _, r in df.iterrows()]
        fold_imps.append(pd.DataFrame(rows_f).mean().rename(f"fold_{f}"))
    fold_imp = pd.concat(fold_imps, axis=1).loc[fs]
    fold_imp.to_csv(T / "study1_shap_by_fold.csv")
    stability = shap_rank_stability(fold_imp)
    coefs = pd.Series(bundle["pipeline"][-1].coef_[0], index=bundle["transformed_feature_names"])
    coefs.rename("coef_standardised").to_csv(T / "study1_lr_coefficients.csv")

    # ---------------- figures
    ft = agree.rename(columns={"rho": "est", "rho_lo": "lo", "rho_hi": "hi"})
    viz.forest_plot(ft, "mean within-CV Spearman ρ with human consensus (95% CI)",
                    ceiling=ceil_est[0], ceiling_ci=(ceil_est[1], ceil_est[2]), name="fig_scorer_agreement")
    viz.forest_plot(agree.rename(columns={"ndcg3": "est", "ndcg3_lo": "lo", "ndcg3_hi": "hi"}),
                    "mean nDCG@3 (95% CI)", name="fig_scorer_ndcg")
    viz.shap_bar(imp, name="fig_shap_global")
    viz.shap_beeswarm(contrib, df[fs])
    viz.roc_pr_curves(df.top2.to_numpy(), {k: oof_store[k] for k in
                      ["M0_keyword_lr", "M1_keyword_tfidf_lr", "M3_plus_req_sbert_lr", "M4_full_lr"]},
                      name="fig_supervised_roc_pr")
    viz.correlation_matrix(df, [c for _, c, *_ in all_scorers], name="fig_scorer_correlation")

    # ---------------- summary + manifest
    summary = {
        "run_date": date.today().isoformat(), "runtime_seconds": round(time.time() - t0, 1),
        "n_cvs_annotated": int(df.cv_id.nunique()), "n_vacancies": int(df.vac_idx.nunique()),
        "n_pairs": int(len(df)), "top2_share": float(df.top2.mean()),
        "human_ceiling_rho": {"est": ceil_est[0], "lo": ceil_est[1], "hi": ceil_est[2]},
        "shap_rank_stability": stability, "diagnostics": diag,
        "environment": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                        "encoder": encoder.name, "encoder_sha256": config.MINILM_SHA256["model.onnx"],
                        "seed": RNG_SEED, "n_bootstrap": B, "reference_date": REF_DATE.isoformat()},
    }
    (M / "study1_summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print(json.dumps({k: summary[k] for k in ("n_pairs", "top2_share", "human_ceiling_rho", "shap_rank_stability")},
                     indent=1, default=float))
    print(f"done in {summary['runtime_seconds']} s")


if __name__ == "__main__":
    main()
