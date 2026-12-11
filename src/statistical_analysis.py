"""Statistical analysis (pipeline stage: Statistical Analysis; paper §3.13, §6.7).

Every resume–JD pair belongs to a JD, and pairs that share a JD are not
independent (the JD's length and vocabulary shift all its similarity scores
together). Tests that assume independence overstate the effective sample size,
so the confirmatory analyses here are JD-clustered:

    GEE logistic regression (exchangeable working correlation, robust SEs)
    Cochran–Mantel–Haenszel test stratified by JD for binary exposures
    within-JD permutation tests
    cluster (JD-level) bootstrap confidence intervals

Every test function returns a TestResult with the fields the paper reports:
hypotheses, test, assumptions, statistic, p-value, effect size and CI.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict, field

import numpy as np
import pandas as pd
from scipy import stats

from . import config


@dataclass
class TestResult:
    hypothesis: str
    h0: str
    h1: str
    test: str
    assumptions: str
    statistic: float | None
    p_value: float | None
    effect_name: str
    effect: float | None
    ci_low: float | None
    ci_high: float | None
    n_pairs: int
    n_groups: int | None
    notes: str = ""
    p_adjusted: float | None = None
    extra: dict = field(default_factory=dict)

    def as_row(self) -> dict:
        d = asdict(self)
        d.pop("extra")
        return d


# ------------------------------------------------------------ descriptives

def descriptive_table(df: pd.DataFrame, features: list[str], group: str | None = None) -> pd.DataFrame:
    """n, missing, mean, SD, median, IQR per feature (optionally per group)."""
    def _desc(s: pd.Series) -> dict:
        s_ = s.dropna()
        return {"n": int(s_.size), "missing": int(s.isna().sum()),
                "mean": s_.mean(), "sd": s_.std(ddof=1), "median": s_.median(),
                "q1": s_.quantile(0.25), "q3": s_.quantile(0.75)}
    rows = []
    groups = [(None, df)] if group is None else list(df.groupby(group))
    for g, sub in groups:
        for f in features:
            rows.append({"feature": f, **({"group": g} if group else {}), **_desc(sub[f])})
    return pd.DataFrame(rows)


# ------------------------------------------------------------ effect sizes

def cliffs_delta(x, y) -> float:
    """Cliff's δ = P(X > Y) − P(X < Y); ranges −1..1 (X = relevant group)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    x, y = x[~np.isnan(x)], y[~np.isnan(y)]
    if not len(x) or not len(y):
        return np.nan
    gt = (x[:, None] > y[None, :]).sum()
    lt = (x[:, None] < y[None, :]).sum()
    return float((gt - lt) / (len(x) * len(y)))


def mann_whitney(x, y, hypothesis: str = "", feature: str = "") -> TestResult:
    """Two-sided Mann–Whitney U with Cliff's δ. NOT cluster-aware: use for
    descriptive comparison only, or on one observation per JD."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    x, y = x[~np.isnan(x)], y[~np.isnan(y)]
    u, p = stats.mannwhitneyu(x, y, alternative="two-sided")
    return TestResult(hypothesis, f"{feature} distributions equal", f"{feature} distributions differ",
                      "Mann–Whitney U (two-sided)", "independent observations; ordinal scale",
                      float(u), float(p), "Cliff's delta", cliffs_delta(x, y), None, None,
                      int(len(x) + len(y)), None, "Not cluster-aware.")


def cramers_v(table: np.ndarray) -> float:
    chi2 = stats.chi2_contingency(table, correction=False)[0]
    n = table.sum()
    k = min(table.shape) - 1
    return float(np.sqrt(chi2 / (n * k))) if n and k else np.nan


# ------------------------------------------------------------ clustered tests

def gee_logistic(df: pd.DataFrame, outcome: str, predictors: list[str], group: str,
                 hypothesis: str = "", focal: str | None = None, standardize: bool = True) -> TestResult:
    """GEE logistic regression clustered by JD.

    Purpose: association of a feature with the binary relevance label while
        accounting for within-JD correlation (H1, H4).
    Inputs: df with outcome (0/1), predictors, group column; `focal` is the
        predictor being tested (default: first predictor).
    Outputs: TestResult with the focal odds ratio per SD and robust 95% CI.
    Assumptions: exchangeable working correlation; robust (sandwich) SEs are
        valid for many clusters (aim for >= 30 JDs); complete cases only.
    """
    import statsmodels.api as sm
    import statsmodels.formula.api as smf

    focal = focal or predictors[0]
    d = df[[outcome, group] + predictors].dropna().copy()
    if standardize:
        for p in predictors:
            sd = d[p].std(ddof=0)
            d[p] = (d[p] - d[p].mean()) / sd if sd > 0 else 0.0
    formula = f"{outcome} ~ " + " + ".join(predictors)
    model = smf.gee(formula, groups=group, data=d, family=sm.families.Binomial(),
                    cov_struct=sm.cov_struct.Exchangeable())
    res = model.fit()
    b, se = res.params[focal], res.bse[focal]
    z = b / se
    lo, hi = res.conf_int().loc[focal]
    return TestResult(hypothesis, f"OR({focal}) = 1", f"OR({focal}) != 1",
                      "GEE logistic regression, exchangeable, robust SE",
                      "clusters independent; enough clusters for sandwich SE; linear in log-odds",
                      float(z), float(res.pvalues[focal]),
                      "odds ratio per SD" if standardize else "odds ratio",
                      float(np.exp(b)), float(np.exp(lo)), float(np.exp(hi)),
                      int(len(d)), int(d[group].nunique()),
                      f"Adjusted for: {', '.join(p for p in predictors if p != focal) or 'none'}.",
                      extra={"summary": str(res.summary())})


def cmh_test(df: pd.DataFrame, exposure: str, outcome: str, group: str,
             hypothesis: str = "") -> TestResult:
    """Cochran–Mantel–Haenszel test of a binary exposure vs binary outcome,
    stratified by JD, with Mantel–Haenszel pooled OR and Breslow–Day test (H5).
    Strata without variation in exposure or outcome carry no information and
    are dropped."""
    from statsmodels.stats.contingency_tables import StratifiedTable

    d = df[[exposure, outcome, group]].dropna()
    tables = []
    for _, sub in d.groupby(group):
        t = pd.crosstab(sub[exposure].astype(int), sub[outcome].astype(int)).reindex(
            index=[1, 0], columns=[1, 0], fill_value=0).to_numpy()
        if t.sum(axis=0).min() > 0 and t.sum(axis=1).min() > 0:
            tables.append(t.astype(float))
    if len(tables) < 2:
        return TestResult(hypothesis, "common OR = 1", "common OR != 1", "Cochran–Mantel–Haenszel",
                          "", None, None, "MH common OR", None, None, None, int(len(d)), len(tables),
                          "Too few informative strata.")
    st = StratifiedTable(tables)
    test = st.test_null_odds(correction=True)
    lo, hi = st.oddsratio_pooled_confint()
    bd = st.test_equal_odds()
    return TestResult(hypothesis, "common OR = 1", "common OR != 1",
                      "Cochran–Mantel–Haenszel (continuity-corrected), stratified by JD",
                      "strata independent; OR homogeneous across strata (see Breslow–Day)",
                      float(test.statistic), float(test.pvalue), "MH common OR",
                      float(st.oddsratio_pooled), float(lo), float(hi),
                      int(sum(t.sum() for t in tables)), len(tables),
                      f"Breslow–Day p = {bd.pvalue:.3g}; {len(tables)} informative JD strata.")


def within_group_permutation_test(df: pd.DataFrame, feature: str, outcome: str, group: str,
                                  n_perm: int = config.N_PERMUTATIONS, seed: int = config.RANDOM_SEED,
                                  hypothesis: str = "") -> TestResult:
    """Permutation test of mean(feature | relevant) − mean(feature | not),
    permuting labels only within each JD (robustness check for H4)."""
    rng = np.random.default_rng(seed)
    d = df[[feature, outcome, group]].dropna()
    groups = [g.index.to_numpy() for _, g in d.groupby(group)]
    y = d[outcome].to_numpy().astype(int)
    x = d[feature].to_numpy()
    pos = {idx: i for i, idx in enumerate(d.index)}
    gidx = [np.array([pos[i] for i in g]) for g in groups]

    def stat(labels):
        return x[labels == 1].mean() - x[labels == 0].mean()

    obs = stat(y)
    count = 0
    for _ in range(n_perm):
        yp = y.copy()
        for g in gidx:
            yp[g] = rng.permutation(yp[g])
        count += abs(stat(yp)) >= abs(obs)
    p = (count + 1) / (n_perm + 1)
    return TestResult(hypothesis, f"no within-JD association of {feature}", "association",
                      f"within-JD permutation test ({n_perm} permutations)",
                      "exchangeability of labels within JD under H0",
                      float(obs), float(p), "difference in means", float(obs), None, None,
                      int(len(d)), len(groups))


def cluster_bootstrap(df: pd.DataFrame, stat_fn, group: str, n_boot: int = config.N_BOOTSTRAP,
                      seed: int = config.RANDOM_SEED, alpha: float = config.ALPHA):
    """Percentile CI for stat_fn(df) by resampling whole JDs with replacement.

    Outputs: (estimate, ci_low, ci_high, bootstrap_values).
    """
    rng = np.random.default_rng(seed)
    groups = df[group].unique()
    by_group = {g: df[df[group] == g] for g in groups}
    est = stat_fn(df)
    vals = []
    for _ in range(n_boot):
        sample = rng.choice(groups, size=len(groups), replace=True)
        boot = pd.concat([by_group[g] for g in sample], ignore_index=True)
        v = stat_fn(boot)
        if v is not None and not np.isnan(v):
            vals.append(v)
    vals = np.array(vals)
    lo, hi = np.quantile(vals, [alpha / 2, 1 - alpha / 2]) if len(vals) else (np.nan, np.nan)
    return float(est), float(lo), float(hi), vals


# ------------------------------------------------------------ ranking metrics

def within_group_spearman(df: pd.DataFrame, score: str, label: str, group: str) -> float:
    """Mean Spearman ρ between score and graded label across JDs
    (JDs with a constant label or score are skipped)."""
    rhos = []
    for _, g in df.groupby(group):
        if g[label].nunique() > 1 and g[score].nunique() > 1:
            rhos.append(stats.spearmanr(g[score], g[label]).statistic)
    return float(np.mean(rhos)) if rhos else np.nan


def mean_ndcg(df: pd.DataFrame, score: str, label: str, group: str, k: int = 5) -> float:
    """Mean nDCG@k across JDs using graded relevance labels."""
    from sklearn.metrics import ndcg_score
    vals = []
    for _, g in df.groupby(group):
        if len(g) > 1 and g[label].max() > 0:
            vals.append(ndcg_score([g[label].to_numpy()], [g[score].to_numpy()], k=k))
    return float(np.mean(vals)) if vals else np.nan


def paired_score_comparison(df: pd.DataFrame, score_a: str, score_b: str, label: str, group: str,
                            metric: str = "spearman", hypothesis: str = "",
                            n_boot: int = config.N_BOOTSTRAP) -> TestResult:
    """Cluster-bootstrap CI for the difference in agreement with human labels
    between two scores computed on the same pairs (H2)."""
    fn = {"spearman": within_group_spearman, "ndcg": mean_ndcg}[metric]

    def delta(d):
        return fn(d, score_a, label, group) - fn(d, score_b, label, group)

    est, lo, hi, vals = cluster_bootstrap(df, delta, group, n_boot=n_boot)
    p = float(min(1.0, 2 * min((vals <= 0).mean(), (vals >= 0).mean()))) if len(vals) else None
    return TestResult(hypothesis, f"agreement({score_a}) = agreement({score_b})", "agreement differs",
                      f"paired cluster bootstrap on Δ within-JD {metric}",
                      "JDs are the independent units", est, p, f"Δ {metric}", est, lo, hi,
                      int(len(df)), int(df[group].nunique()),
                      "p-value from bootstrap distribution (approximate).")


# ------------------------------------------------------------ multiple testing

def holm_adjust(results: list[TestResult], alpha: float = config.ALPHA) -> list[TestResult]:
    """Holm–Bonferroni adjustment over a confirmatory family (fills p_adjusted)."""
    from statsmodels.stats.multitest import multipletests
    idx = [i for i, r in enumerate(results) if r.p_value is not None]
    if idx:
        adj = multipletests([results[i].p_value for i in idx], alpha=alpha, method="holm")[1]
        for i, a in zip(idx, adj):
            results[i].p_adjusted = float(a)
    return results


def results_table(results: list[TestResult]) -> pd.DataFrame:
    return pd.DataFrame([r.as_row() for r in results])


# ------------------------------------------------------------ annotation agreement

def weighted_kappa(a, b) -> float:
    """Quadratic-weighted Cohen's κ for two annotators' graded labels."""
    from sklearn.metrics import cohen_kappa_score
    return float(cohen_kappa_score(a, b, weights="quadratic"))


def kappa_with_ci(a, b, n_boot: int = config.N_BOOTSTRAP, seed: int = config.RANDOM_SEED):
    """Weighted κ with a bootstrap 95% CI (resampling pairs)."""
    a, b = np.asarray(a), np.asarray(b)
    rng = np.random.default_rng(seed)
    est = weighted_kappa(a, b)
    vals = []
    for _ in range(n_boot):
        i = rng.integers(0, len(a), len(a))
        if len(set(a[i])) > 1 or len(set(b[i])) > 1:
            vals.append(weighted_kappa(a[i], b[i]))
    lo, hi = np.quantile(vals, [0.025, 0.975])
    return est, float(lo), float(hi)
