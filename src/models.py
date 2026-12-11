"""Predictive modelling (pipeline stage: Predictive Model; paper §3.12, §6.5).

Target: binary relevance derived from blinded human annotation
(e.g. adjudicated grade 2 = "strong" vs 0/1). It is NOT a shortlisting outcome
unless genuine outcome data is used, and results must be described accordingly.

All evaluation is out-of-fold under StratifiedGroupKFold with JD as the group,
so no JD contributes to both training and testing. Every preprocessing step
(imputation, scaling) sits inside the sklearn Pipeline, so it is fitted on
training folds only.
"""
from __future__ import annotations

from datetime import date
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss,
                             confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from . import config

# Pre-specified nested feature sets (frozen in paper/00_research_design.md).
LEXICAL = ["skill_coverage", "required_skill_coverage", "important_keyword_coverage"]
FEATURE_SETS: dict[str, list[str]] = {
    "M0_keyword": LEXICAL,
    "M1_keyword_tfidf": LEXICAL + ["tfidf_sim"],
    "M2_plus_doc_sbert": LEXICAL + ["tfidf_sim", "sbert_doc_trunc", "sbert_doc_chunked"],
    "M3_plus_req_sbert": LEXICAL + ["tfidf_sim", "req_sim_mean", "req_sim_min", "req_sim_max",
                                    "req_sim_weighted", "req_sim_required_mean", "resp_sim_mean"],
}
FEATURE_SETS["M4_full"] = FEATURE_SETS["M3_plus_req_sbert"] + [
    "evidenced_skill_coverage", "technical_skill_coverage", "soft_skill_coverage",
    "exp_meets", "exp_ratio_capped", "edu_meets", "n_quantified_achievements",
    "section_completeness", "action_verb_rate",
]
COMPONENT_COLUMNS = ["comp_skill", "comp_semantic", "comp_experience", "comp_education", "comp_keyword"]


def make_model(kind: str = "lr", seed: int = config.RANDOM_SEED) -> Pipeline:
    """Model factory.

    lr: median imputation + missing indicators, standardisation, L2 logistic
        regression (C=1, default; not tuned, to keep the baseline honest).
    rf: median imputation + missing indicators, 500-tree random forest with
        min_samples_leaf=5 to limit overfitting on small data.
    """
    impute = SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)
    if kind == "lr":
        return Pipeline([("impute", impute), ("scale", StandardScaler()),
                         ("clf", LogisticRegression(max_iter=5000, C=1.0))])
    if kind == "rf":
        return Pipeline([("impute", impute),
                         ("clf", RandomForestClassifier(n_estimators=500, min_samples_leaf=5,
                                                        random_state=seed, n_jobs=-1))])
    raise ValueError(kind)


def _best_f1_threshold(y, p) -> float:
    grid = np.unique(np.round(p, 3))
    if len(grid) > 200:
        grid = np.quantile(p, np.linspace(0.01, 0.99, 99))
    scores = [f1_score(y, (p >= t).astype(int), zero_division=0) for t in grid]
    return float(grid[int(np.argmax(scores))]) if len(grid) else 0.5


def grouped_oof_predictions(df: pd.DataFrame, features: list[str], label: str, group: str,
                            kind: str = "lr", n_splits: int = config.N_CV_SPLITS,
                            seed: int = config.RANDOM_SEED) -> pd.DataFrame:
    """Out-of-fold probabilities with JD-grouped, label-stratified folds.

    Purpose: leakage-aware performance estimates for RQ4/H3.
    Inputs: pair-level dataframe; feature list; binary label; group column.
    Outputs: dataframe (index aligned to df) with columns prob, fold, threshold,
        where threshold was chosen to maximise F1 by an inner grouped CV on the
        training part of each fold (never on the test fold).
    """
    X, y, g = df[features], df[label].astype(int).to_numpy(), df[group].to_numpy()
    out = pd.DataFrame(index=df.index, columns=["prob", "fold", "threshold"], dtype=float)
    outer = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for fold, (tr, te) in enumerate(outer.split(X, y, g)):
        inner = StratifiedGroupKFold(n_splits=min(3, len(np.unique(g[tr]))), shuffle=True, random_state=seed)
        inner_p = np.zeros(len(tr))
        for itr, ite in inner.split(X.iloc[tr], y[tr], g[tr]):
            m = make_model(kind, seed).fit(X.iloc[tr].iloc[itr], y[tr][itr])
            inner_p[ite] = m.predict_proba(X.iloc[tr].iloc[ite])[:, 1]
        thr = _best_f1_threshold(y[tr], inner_p)
        model = make_model(kind, seed).fit(X.iloc[tr], y[tr])
        out.iloc[te, 0] = model.predict_proba(X.iloc[te])[:, 1]
        out.iloc[te, 1] = fold
        out.iloc[te, 2] = thr
    return out


def evaluate_binary(y, prob, threshold) -> dict:
    """Standard metrics. `threshold` may be a scalar or per-row array."""
    y = np.asarray(y).astype(int)
    prob = np.asarray(prob, float)
    pred = (prob >= np.asarray(threshold, float)).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "n": int(len(y)), "positives": int(y.sum()),
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "roc_auc": roc_auc_score(y, prob) if len(set(y)) > 1 else np.nan,
        "pr_auc": average_precision_score(y, prob) if len(set(y)) > 1 else np.nan,
        "brier": brier_score_loss(y, prob),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def compare_feature_sets(df: pd.DataFrame, label: str, group: str, kinds=("lr",),
                         feature_sets: dict[str, list[str]] | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate every (feature set, model kind) under the same grouped folds.

    Outputs: (metrics table, dataframe of OOF probabilities, one column per model).
    Feature sets with columns absent from df are skipped with a note, e.g. when
    semantic features were not computed.
    """
    feature_sets = feature_sets or FEATURE_SETS
    rows, oof = [], pd.DataFrame(index=df.index)
    for name, feats in feature_sets.items():
        missing = [f for f in feats if f not in df.columns]
        if missing:
            rows.append({"model": name, "note": f"skipped, missing columns: {missing}"})
            continue
        for kind in kinds:
            pred = grouped_oof_predictions(df, feats, label, group, kind)
            key = f"{name}_{kind}"
            oof[key] = pred["prob"]
            rows.append({"model": key, "n_features": len(feats),
                         **evaluate_binary(df[label], pred["prob"], pred["threshold"])})
    return pd.DataFrame(rows), oof


def delta_auc_cluster_ci(df: pd.DataFrame, label: str, group: str, prob_a: pd.Series, prob_b: pd.Series,
                         n_boot: int = config.N_BOOTSTRAP, seed: int = config.RANDOM_SEED) -> dict:
    """ΔAUC (a − b) on the same OOF predictions with a JD-cluster bootstrap CI (H3)."""
    from .statistical_analysis import cluster_bootstrap
    d = pd.DataFrame({"y": df[label].astype(int), "g": df[group], "a": prob_a, "b": prob_b}).dropna()

    def delta(x):
        if x["y"].nunique() < 2:
            return np.nan
        return roc_auc_score(x["y"], x["a"]) - roc_auc_score(x["y"], x["b"])

    est, lo, hi, vals = cluster_bootstrap(d, delta, "g", n_boot, seed)
    p = float(min(1.0, 2 * min((vals <= 0).mean(), (vals >= 0).mean()))) if len(vals) else np.nan
    return {"delta_auc": est, "ci_low": lo, "ci_high": hi, "p_boot": p, "n_boot_valid": int(len(vals))}


def evaluate_weighting_schemes(df: pd.DataFrame, label: str, group: str, graded_label: str | None = None) -> pd.DataFrame:
    """Compare equal, expert and LR-learned component weighting (held-out).

    Requires component columns comp_* (0–100, NaN where not applicable).
    Equal and expert schemes need no training; the LR scheme is evaluated
    out-of-fold. Reported: ROC-AUC and (if graded labels exist) within-JD
    Spearman ρ.
    """
    from .feature_engineering import combine_components
    from .statistical_analysis import within_group_spearman

    comps = df[COMPONENT_COLUMNS].rename(columns=lambda c: c.replace("comp_", ""))
    as_dicts = comps.apply(lambda r: {k: (None if pd.isna(v) else v) for k, v in r.items()}, axis=1)
    scores = pd.DataFrame(index=df.index)
    scores["equal"] = as_dicts.map(lambda d: combine_components(d, "equal"))
    scores["expert"] = as_dicts.map(lambda d: combine_components(d, "expert"))
    scores["lr_learned"] = grouped_oof_predictions(df, COMPONENT_COLUMNS, label, group, "lr")["prob"]
    rows = []
    for s in scores.columns:
        valid = scores[s].notna()
        y = df.loc[valid, label].astype(int)
        row = {"scheme": s, "n": int(valid.sum()),
               "roc_auc": roc_auc_score(y, scores.loc[valid, s]) if y.nunique() > 1 else np.nan}
        if graded_label:
            tmp = df.loc[valid, [group, graded_label]].assign(score=scores.loc[valid, s].astype(float))
            row["within_jd_spearman"] = within_group_spearman(tmp, "score", graded_label, group)
        rows.append(row)
    return pd.DataFrame(rows)


def fit_final_model(df: pd.DataFrame, features: list[str], label: str, kind: str = "lr",
                    label_definition: str = "", semantic_encoder: str | None = None) -> dict:
    """Fit on all annotated data and package everything the app needs.

    Outputs a bundle dict: pipeline, features, background mean of the
    transformed training matrix (for linear SHAP), metadata for the model card.
    """
    pipe = make_model(kind).fit(df[features], df[label].astype(int))
    transformed = pipe[:-1].transform(df[features])
    return {
        "pipeline": pipe, "kind": kind, "features": features,
        "transformed_feature_names": list(pipe[:-1].get_feature_names_out(features)),
        "background_mean": np.asarray(transformed).mean(axis=0),
        "background_sample": df[features].sample(min(200, len(df)), random_state=config.RANDOM_SEED),
        "label_definition": label_definition, "semantic_encoder": semantic_encoder,
        "n_train": int(len(df)), "positive_rate": float(df[label].mean()),
        "created": date.today().isoformat(),
    }


def save_bundle(bundle: dict, path: Path | str) -> None:
    joblib.dump(bundle, path)


def load_bundle(path: Path | str) -> dict | None:
    path = Path(path)
    return joblib.load(path) if path.exists() else None
