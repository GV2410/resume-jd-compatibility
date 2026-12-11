"""Evaluation against gold annotations (RQ1, RQ5) and threshold calibration.

Gold files are produced by humans in Phases 3 and 7; see
paper/annotation_guidelines.md for their formats.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config


def set_prf(gold: set, pred: set) -> tuple[int, int, int]:
    """(true positives, false positives, false negatives) for one document."""
    return len(gold & pred), len(pred - gold), len(gold - pred)


def extraction_scores(gold: list[set], pred: list[set], n_boot: int = config.N_BOOTSTRAP,
                      seed: int = config.RANDOM_SEED) -> pd.DataFrame:
    """Micro and macro precision/recall/F1 with document-level bootstrap CIs.

    Purpose: RQ1 skill-extraction accuracy.
    Inputs: per-document gold and predicted sets of canonical skills.
    Outputs: dataframe with rows micro/macro and columns precision, recall,
        f1 and their 95% CIs.
    Assumptions: documents are the independent units; macro averages skip
        documents with no gold and no predicted skills.
    """
    counts = np.array([set_prf(g, p) for g, p in zip(gold, pred)], dtype=float)

    def micro(c):
        tp, fp, fn = c.sum(axis=0)
        p = tp / (tp + fp) if tp + fp else np.nan
        r = tp / (tp + fn) if tp + fn else np.nan
        f = 2 * p * r / (p + r) if p and r else 0.0
        return p, r, f

    def macro(c):
        vals = []
        for tp, fp, fn in c:
            if tp + fp + fn == 0:
                continue
            p = tp / (tp + fp) if tp + fp else 0.0
            r = tp / (tp + fn) if tp + fn else 0.0
            vals.append((p, r, 2 * p * r / (p + r) if p + r else 0.0))
        return tuple(np.mean(vals, axis=0)) if vals else (np.nan,) * 3

    rng = np.random.default_rng(seed)
    rows = []
    for name, fn_ in (("micro", micro), ("macro", macro)):
        est = fn_(counts)
        boots = np.array([fn_(counts[rng.integers(0, len(counts), len(counts))]) for _ in range(n_boot)])
        lo, hi = np.nanquantile(boots, 0.025, axis=0), np.nanquantile(boots, 0.975, axis=0)
        rows.append({"average": name, "precision": est[0], "precision_ci": (lo[0], hi[0]),
                     "recall": est[1], "recall_ci": (lo[1], hi[1]), "f1": est[2], "f1_ci": (lo[2], hi[2]),
                     "n_documents": len(counts)})
    return pd.DataFrame(rows)


def error_analysis(gold: list[set], pred: list[set], doc_ids: list) -> pd.DataFrame:
    """Every false positive and false negative, for the qualitative error table."""
    rows = []
    for d, g, p in zip(doc_ids, gold, pred):
        rows += [{"doc_id": d, "error": "false_positive", "skill": s} for s in sorted(p - g)]
        rows += [{"doc_id": d, "error": "false_negative", "skill": s} for s in sorted(g - p)]
    return pd.DataFrame(rows)


def calibrate_requirement_thresholds(sims: np.ndarray, gold_status: np.ndarray,
                                     grid: np.ndarray | None = None) -> dict:
    """Choose (partial, match) cosine cut-points that best reproduce annotators'
    Met / Partial / Unmet labels (macro-F1), for requirement-level similarity.

    Must be run on a calibration split and evaluated on held-out requirements;
    the chosen values then replace the PROVISIONAL ones in config.py.
    """
    from sklearn.metrics import f1_score
    grid = grid if grid is not None else np.round(np.arange(0.20, 0.90, 0.01), 2)
    best = (-1, None, None)
    for lo in grid:
        for hi in grid[grid > lo]:
            pred = np.where(sims >= hi, "Met", np.where(sims >= lo, "Partial", "Unmet"))
            f = f1_score(gold_status, pred, average="macro", labels=["Met", "Partial", "Unmet"], zero_division=0)
            if f > best[0]:
                best = (f, lo, hi)
    return {"macro_f1": best[0], "partial_threshold": best[1], "match_threshold": best[2]}


def gap_flag_agreement(system_status: pd.Series, gold_status: pd.Series) -> dict:
    """Precision/recall of the system's 'Missing' flags against annotator 'Unmet'
    (RQ5): of the requirements we flag as missing, how many did annotators
    judge unmet, and how many unmet requirements did we flag?"""
    sys_missing = system_status.eq("Missing")
    gold_unmet = gold_status.eq("Unmet")
    tp = int((sys_missing & gold_unmet).sum())
    fp = int((sys_missing & ~gold_unmet).sum())
    fn = int((~sys_missing & gold_unmet).sum())
    p = tp / (tp + fp) if tp + fp else np.nan
    r = tp / (tp + fn) if tp + fn else np.nan
    return {"precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p and r else np.nan,
            "tp": tp, "fp": fp, "fn": fn, "n": int(len(system_status))}
