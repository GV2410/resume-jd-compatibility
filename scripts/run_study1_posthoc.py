"""POST-HOC, EXPLORATORY (decision_log D4): vacancy-adjusted agreement.

Removes vacancy main effects from both the scores and the human relevance, then
recomputes within-CV Spearman ρ, to ask whether any scorer captures
resume-specific fit beyond stable vacancy-level preferences.
Run after scripts/run_study1.py.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import config  # noqa: E402

sys.path.insert(0, str(ROOT / "scripts"))
from run_study1 import SCORERS, boot_mean, per_cv_spearman  # noqa: E402


def main():
    df = pd.read_csv(config.PROCESSED_DIR / "study1_pair_features.csv")
    df["rel"] = -df["mean_rank"]
    tot = df.groupby("vac_idx")["rel"].agg(["sum", "count"])
    loo = [(tot.loc[v, "sum"] - r) / (tot.loc[v, "count"] - 1) for v, r in zip(df.vac_idx, df.rel)]
    df["rel_adj"] = df["rel"] - np.array(loo)
    rows = []
    for sid, col, label, fam in SCORERS:
        df[col + "_adj"] = df[col] - df.groupby("vac_idx")[col].transform("mean")
        raw = boot_mean(per_cv_spearman(df, col, "rel"))
        adj = boot_mean(per_cv_spearman(df, col + "_adj", "rel_adj"))
        rows.append({"id": sid, "label": label, "family": fam, "rho_raw": raw[0],
                     "rho_adj": adj[0], "rho_adj_lo": adj[1], "rho_adj_hi": adj[2], "n_cv": adj[3]})
    # inter-annotator agreement after removing each annotator's vacancy means
    for a in ("a1_rank", "a2_rank"):
        df[a + "_adj"] = -(df[a] - df.groupby("vac_idx")[a].transform("mean"))
    ceil_adj = pd.Series({cv: spearmanr(g.a1_rank_adj, g.a2_rank_adj).statistic
                          for cv, g in df.groupby("cv_id") if g.a1_rank_adj.nunique() > 1 and g.a2_rank_adj.nunique() > 1})
    c = boot_mean(ceil_adj)
    rows.append({"id": "H", "label": "Inter-annotator (vacancy-adjusted)", "family": "control",
                 "rho_raw": np.nan, "rho_adj": c[0], "rho_adj_lo": c[1], "rho_adj_hi": c[2], "n_cv": c[3]})
    out = pd.DataFrame(rows)
    out.to_csv(config.TABLES_DIR / "study1_posthoc_vacancy_adjusted.csv", index=False)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
