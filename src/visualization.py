"""Figures for the paper (results/figures). Every function saves a PNG at
300 dpi and returns the path, so notebooks and scripts produce identical files.
Figures are only generated from real experiment outputs."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_curve  # noqa: E402

from . import config  # noqa: E402

plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 300, "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titlesize": 10})
INK, GREY = "#1D3557", "#9CA3AF"


def _save(fig, name: str, out_dir: Path) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.png"
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def label_distribution(df, label, out_dir=config.FIGURES_DIR, name="fig_label_distribution"):
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    counts = df[label].value_counts().sort_index()
    ax.bar(counts.index.astype(str), counts.values, color=INK)
    ax.set_xlabel(label)
    ax.set_ylabel("pairs")
    return _save(fig, name, out_dir)


def feature_by_label(df, features, label, out_dir=config.FIGURES_DIR, name="fig_similarity_by_label"):
    """Box plots of each feature by relevance grade (one panel per feature)."""
    n = len(features)
    fig, axes = plt.subplots(1, n, figsize=(2.3 * n, 2.6), squeeze=False)
    for ax, f in zip(axes[0], features):
        groups = [g[f].dropna().to_numpy() for _, g in df.groupby(label)]
        ax.boxplot(groups, tick_labels=[str(k) for k in sorted(df[label].unique())], widths=0.6,
                   medianprops={"color": INK})
        ax.set_title(f, fontsize=8)
        ax.set_xlabel(label)
    return _save(fig, name, out_dir)


def correlation_matrix(df, features, out_dir=config.FIGURES_DIR, name="fig_feature_correlation"):
    """Spearman correlations (robust to skewed features)."""
    corr = df[features].corr(method="spearman")
    fig, ax = plt.subplots(figsize=(0.45 * len(features) + 2, 0.45 * len(features) + 1.5))
    im = ax.imshow(corr, vmin=-1, vmax=1, cmap="RdBu_r")
    ax.set_xticks(range(len(features)), features, rotation=90, fontsize=7)
    ax.set_yticks(range(len(features)), features, fontsize=7)
    fig.colorbar(im, ax=ax, shrink=0.7, label="Spearman ρ")
    return _save(fig, name, out_dir)


def roc_pr_curves(y, probs: dict, out_dir=config.FIGURES_DIR, name="fig_roc_pr"):
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.6, 3))
    for label, p in probs.items():
        fpr, tpr, _ = roc_curve(y, p)
        prec, rec, _ = precision_recall_curve(y, p)
        a.plot(fpr, tpr, lw=1.2, label=label)
        b.plot(rec, prec, lw=1.2, label=label)
    a.plot([0, 1], [0, 1], ls="--", color=GREY, lw=0.8)
    b.axhline(np.mean(y), ls="--", color=GREY, lw=0.8)
    a.set(xlabel="false positive rate", ylabel="true positive rate", title="ROC (out-of-fold)")
    b.set(xlabel="recall", ylabel="precision", title="Precision–recall (out-of-fold)")
    a.legend(fontsize=6, frameon=False)
    return _save(fig, name, out_dir)


def confusion(y, pred, out_dir=config.FIGURES_DIR, name="fig_confusion"):
    cm = confusion_matrix(y, pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(2.8, 2.5))
    ax.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, str(v), ha="center", va="center")
    ax.set_xticks([0, 1], ["pred 0", "pred 1"])
    ax.set_yticks([0, 1], ["true 0", "true 1"])
    return _save(fig, name, out_dir)


def reliability(y, prob, out_dir=config.FIGURES_DIR, name="fig_reliability", n_bins=10):
    """Calibration (reliability) curve of out-of-fold probabilities."""
    from sklearn.calibration import calibration_curve
    frac, mean_pred = calibration_curve(y, prob, n_bins=n_bins, strategy="quantile")
    fig, ax = plt.subplots(figsize=(3, 3))
    ax.plot([0, 1], [0, 1], ls="--", color=GREY, lw=0.8)
    ax.plot(mean_pred, frac, marker="o", ms=3, color=INK)
    ax.set(xlabel="mean predicted probability", ylabel="observed share relevant", title="Calibration (out-of-fold)")
    return _save(fig, name, out_dir)


def model_comparison(metrics: pd.DataFrame, metric="roc_auc", out_dir=config.FIGURES_DIR,
                     name="fig_model_comparison"):
    m = metrics.dropna(subset=[metric])
    fig, ax = plt.subplots(figsize=(4.2, 0.35 * len(m) + 1))
    ax.barh(m["model"], m[metric], color=INK)
    ax.set_xlabel(f"{metric} (out-of-fold, JD-grouped CV)")
    ax.invert_yaxis()
    return _save(fig, name, out_dir)


def shap_bar(importance: pd.Series, out_dir=config.FIGURES_DIR, name="fig_shap_global"):
    """Mean |SHAP| per feature (log-odds)."""
    imp = importance.sort_values()
    fig, ax = plt.subplots(figsize=(4.2, 0.3 * len(imp) + 1))
    ax.barh(imp.index, imp.values, color=INK)
    ax.set_xlabel("mean |SHAP value| (log-odds)")
    return _save(fig, name, out_dir)


def before_after(before, after, out_dir=config.FIGURES_DIR, name="fig_before_after"):
    """Paired rater scores for original vs revised resumes."""
    fig, ax = plt.subplots(figsize=(3, 3))
    for b, a in zip(before, after):
        ax.plot([0, 1], [b, a], color=GREY, lw=0.7)
    ax.scatter(np.zeros(len(before)), before, color=INK, s=10)
    ax.scatter(np.ones(len(after)), after, color=INK, s=10)
    ax.set_xticks([0, 1], ["original", "revised"])
    ax.set_ylabel("blinded rater score")
    return _save(fig, name, out_dir)


# ---------------------------------------------------------------- Study 1 figures
# Okabe–Ito colour-blind-safe palette; families also differ by marker shape.
FAMILY_STYLE = {
    "keyword": ("#E69F00", "s"), "lexical": ("#56B4E9", "D"),
    "semantic, whole-document": ("#009E73", "^"), "semantic, requirement-level": ("#0072B2", "o"),
    "combined": ("#CC79A7", "P"), "control": ("#555555", "X"), "supervised": ("#D55E00", "v"),
}


def forest_plot(tab: pd.DataFrame, xlabel: str, ceiling=None, ceiling_ci=None,
                out_dir=config.FIGURES_DIR, name="fig_scorer_agreement"):
    """Estimate and 95% CI per scorer; columns label, family, est, lo, hi."""
    tab = tab.sort_values("est")
    fig, ax = plt.subplots(figsize=(6.4, 0.3 * len(tab) + 1.2))
    for yi, r in enumerate(tab.itertuples()):
        c, m = FAMILY_STYLE.get(r.family, ("#333333", "o"))
        ax.plot([r.lo, r.hi], [yi, yi], color=c, lw=1.6)
        ax.plot(r.est, yi, marker=m, color=c, ms=6, ls="none")
    if ceiling is not None:
        if ceiling_ci is not None:
            ax.axvspan(*ceiling_ci, color=GREY, alpha=0.18, lw=0)
        ax.axvline(ceiling, color="#555555", ls="--", lw=1)
        ax.annotate("inter-annotator agreement", (ceiling, len(tab) - 0.5), fontsize=7, color="#555555",
                    ha="center", va="bottom", annotation_clip=False)
    ax.axvline(0, color=GREY, lw=0.8)
    ax.set_yticks(range(len(tab)), tab["label"])
    ax.set_xlabel(xlabel)
    fams = [f for f in FAMILY_STYLE if f in set(tab["family"])]
    ax.legend(handles=[plt.Line2D([], [], color=FAMILY_STYLE[f][0], marker=FAMILY_STYLE[f][1], label=f)
                       for f in fams], fontsize=7, frameon=False, loc="lower right")
    return _save(fig, name, out_dir)


def token_length_hist(lengths: dict, limit: int, out_dir=config.FIGURES_DIR, name="fig_token_lengths"):
    fig, ax = plt.subplots(figsize=(5.6, 3))
    for (label, vals), (c, h) in zip(lengths.items(), [("#0072B2", "//"), ("#E69F00", "..")]):
        vals = np.asarray(vals)
        ax.hist(vals, bins=20, alpha=0.55, color=c, hatch=h, edgecolor="white",
                label=f"{label} (n={len(vals)}; {np.mean(vals > limit):.0%} exceed {limit})")
    ax.axvline(limit, color="#D55E00", lw=1.5)
    ax.set_xlabel("WordPiece tokens before truncation")
    ax.set_ylabel("documents")
    ax.legend(fontsize=7, frameon=False)
    return _save(fig, name, out_dir)


def vacancy_rank_plot(pairs: pd.DataFrame, titles: dict, out_dir=config.FIGURES_DIR, name="fig_vacancy_prior"):
    """Consensus rank received by each vacancy across the annotated CVs."""
    order = sorted(pairs["vac_idx"].unique())
    data = [pairs.loc[pairs.vac_idx == v, "mean_rank"].to_numpy() for v in order]
    fig, ax = plt.subplots(figsize=(5.8, 3))
    ax.boxplot(data, vert=False, widths=0.5, medianprops={"color": "#D55E00"})
    rng = np.random.default_rng(0)
    for i, d in enumerate(data, start=1):
        ax.plot(d, i + rng.uniform(-0.15, 0.15, len(d)), "o", ms=2.5, color=INK, alpha=0.6)
    ax.set_yticks(range(1, len(order) + 1), [f"V{v}: {titles[v][:34]}" for v in order])
    ax.set_xlabel("consensus rank across CVs (1 = most relevant)")
    ax.invert_yaxis()
    return _save(fig, name, out_dir)


def shap_beeswarm(contrib: pd.DataFrame, values: pd.DataFrame, top=10, out_dir=config.FIGURES_DIR,
                  name="fig_shap_beeswarm"):
    """Per-pair SHAP value per feature, coloured by the standardised feature value."""
    order = contrib.abs().mean().sort_values(ascending=False).index[:top][::-1]
    fig, ax = plt.subplots(figsize=(6.2, 0.34 * len(order) + 1.1))
    rng = np.random.default_rng(0)
    sc = None
    for i, f in enumerate(order):
        v = values[f].astype(float)
        z = ((v - v.mean()) / (v.std() or 1.0)).fillna(0).clip(-2, 2)
        sc = ax.scatter(contrib[f], i + rng.uniform(-0.2, 0.2, len(v)), c=z, cmap="coolwarm", s=8, alpha=0.8)
    ax.axvline(0, color=GREY, lw=0.8)
    ax.set_yticks(range(len(order)), order)
    ax.set_xlabel("SHAP value (log-odds contribution)")
    fig.colorbar(sc, ax=ax, pad=0.01).set_label("feature value (z-score)")
    return _save(fig, name, out_dir)
