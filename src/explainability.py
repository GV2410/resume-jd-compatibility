"""Model explanations (pipeline stage: SHAP / Explainability; paper §3.14, §6.8).

For the logistic-regression model, SHAP values under the interventional
(independent-features) assumption have a closed form: in log-odds space the
contribution of transformed feature j is  coef_j * (z_j - E[z_j]),  which is
what shap.LinearExplainer computes. We compute it directly so the app does not
depend on the shap package; notebooks use shap for plots and for TreeSHAP on
the random forest.

Interpretation limits (to state in the paper and the UI):
  - contributions describe how the model responds to features, not causes of
    relevance or of hiring decisions;
  - with correlated features (TF-IDF and skill coverage, say) credit is split
    in ways that depend on the independence assumption.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

FEATURE_LABELS = {
    "skill_coverage": "share of JD skills found",
    "required_skill_coverage": "share of required JD skills found",
    "preferred_skill_coverage": "share of preferred JD skills found",
    "evidenced_skill_coverage": "JD skills backed by experience or projects",
    "technical_skill_coverage": "technical skill coverage",
    "soft_skill_coverage": "soft skill coverage",
    "important_keyword_coverage": "JD key terms used in the resume",
    "tfidf_sim": "word overlap with the JD (TF-IDF)",
    "sbert_doc_trunc": "whole-document semantic similarity (truncated)",
    "sbert_doc_chunked": "whole-document semantic similarity (chunked)",
    "req_sim_mean": "average evidence strength across requirements",
    "req_sim_min": "weakest requirement's evidence",
    "req_sim_max": "strongest requirement's evidence",
    "req_sim_weighted": "requirement evidence (required weighted higher)",
    "req_sim_required_mean": "evidence for required items",
    "resp_sim_mean": "evidence for listed responsibilities",
    "exp_meets": "meets stated experience requirement",
    "exp_ratio_capped": "experience relative to requirement",
    "edu_meets": "meets stated degree requirement",
    "n_quantified_achievements": "lines with measurable results",
    "section_completeness": "standard sections present",
    "action_verb_rate": "lines starting with an action verb",
}


def _base_feature(transformed_name: str, features: list[str]) -> str:
    """Map a transformed column name (incl. missing indicators) back to its feature."""
    name = transformed_name.replace("missingindicator_", "")
    for f in sorted(features, key=len, reverse=True):
        if name == f or name.endswith(f):
            return f
    return name


def linear_contributions(bundle: dict, row: dict) -> tuple[float, pd.DataFrame]:
    """Exact SHAP values (log-odds) for one pair under the LR bundle.

    Inputs: model bundle from models.fit_final_model (kind "lr"); feature dict.
    Outputs: (base_value in log-odds, dataframe feature/value/contribution
        sorted by |contribution|). Missing-indicator contributions are added to
        their base feature so each feature appears once.
    """
    pipe, feats = bundle["pipeline"], bundle["features"]
    X = pd.DataFrame([{f: row.get(f, np.nan) for f in feats}])
    z = np.asarray(pipe[:-1].transform(X))[0]
    clf = pipe[-1]
    coef = clf.coef_[0]
    mean = bundle["background_mean"]
    contrib = coef * (z - mean)
    base = float(clf.intercept_[0] + coef @ mean)
    names = bundle["transformed_feature_names"]
    df = pd.DataFrame({"feature": [_base_feature(n, feats) for n in names], "contribution": contrib})
    df = df.groupby("feature", as_index=False)["contribution"].sum()
    df["value"] = df["feature"].map(lambda f: row.get(f, np.nan))
    df["label"] = df["feature"].map(lambda f: FEATURE_LABELS.get(f, f.replace("_", " ")))
    return base, df.reindex(df["contribution"].abs().sort_values(ascending=False).index).reset_index(drop=True)


def tree_shap_values(bundle: dict, X: pd.DataFrame):
    """TreeSHAP values for the random-forest bundle (notebook use).

    Returns a shap.Explanation for the positive class on the imputed matrix.
    """
    import shap
    pipe = bundle["pipeline"]
    Z = pd.DataFrame(pipe[:-1].transform(X[bundle["features"]]), columns=bundle["transformed_feature_names"])
    explainer = shap.TreeExplainer(pipe[-1])
    sv = explainer(Z)
    return sv[..., 1] if sv.values.ndim == 3 else sv


def plain_language(contribs: pd.DataFrame, top_k: int = 3, min_abs: float = 0.05) -> dict[str, list[str]]:
    """Top positive and negative contributors as short sentences."""
    def fmt(v):
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return "not available"
        return f"{v:.2f}" if abs(v) < 10 else f"{v:.0f}"

    pos = contribs[contribs["contribution"] > min_abs].head(top_k)
    neg = contribs[contribs["contribution"] < -min_abs].head(top_k)
    return {
        "positive": [f"{r.label} ({fmt(r.value)}) pushed the indicator up" for r in pos.itertuples()],
        "negative": [f"{r.label} ({fmt(r.value)}) pulled the indicator down" for r in neg.itertuples()],
    }


def global_importance_by_fold(fold_bundles: list[dict], X: pd.DataFrame) -> pd.DataFrame:
    """Mean |SHAP| per feature for each fold's LR model (for the stability check)."""
    rows = []
    for i, b in enumerate(fold_bundles):
        vals = []
        for _, r in X.iterrows():
            _, c = linear_contributions(b, r.to_dict())
            vals.append(c.set_index("feature")["contribution"].abs())
        rows.append(pd.concat(vals, axis=1).mean(axis=1).rename(f"fold_{i}"))
    return pd.concat(rows, axis=1)


def shap_rank_stability(importance: pd.DataFrame) -> float:
    """Mean pairwise Spearman correlation of feature-importance rankings across
    folds. Values near 1 mean the explanation is stable; report alongside SHAP."""
    from itertools import combinations
    from scipy.stats import spearmanr
    cols = importance.columns
    rhos = [spearmanr(importance[a], importance[b]).statistic for a, b in combinations(cols, 2)]
    return float(np.mean(rhos)) if rhos else np.nan
