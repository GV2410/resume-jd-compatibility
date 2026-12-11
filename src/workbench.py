"""Evidence workbench: which line of a CV does the work, and what a rewrite buys.

Competing tools rewrite a CV with a language model and hand back text. This does
the opposite: the person writes, and the tool measures. Three questions it
answers, all from the same requirement × sentence similarity matrix the report
already computes:

1. **Leverage** — how many of the posting's requirements does each line of the CV
   actually support? A line that supports several requirements is carrying the
   application.
2. **Dead weight** — which lines support nothing in this posting? They are
   candidates for the space a missing requirement needs.
3. **What a rewrite buys** — for a draft line the person types, which
   requirements would it cover, and by how much would it improve on the evidence
   already there?

Nothing here writes text for the user, and question 3 warns when a draft claims a
skill that appears nowhere else in the CV.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config
from .skill_extraction import find_skills

MATCH, PARTIAL = config.REQ_MATCH_THRESHOLD, config.REQ_PARTIAL_THRESHOLD


def _similarity_matrix(requirements, sentences, encoder) -> np.ndarray:
    if not requirements or not sentences:
        return np.zeros((len(requirements), len(sentences)))
    req_vecs = encoder.encode([r.text for r in requirements])
    sent_vecs = encoder.encode(list(sentences))
    return np.clip(req_vecs @ sent_vecs.T, -1.0, 1.0)


def line_leverage(result: dict, encoder, partial: float = PARTIAL) -> pd.DataFrame:
    """Per CV line: how many requirements it supports, and how strongly.

    Outputs columns: Line, Supports (count of requirements where this line is the
    best evidence above `partial`), Best requirement, Strength, Section.
    """
    profile, jd = result["resume_profile"], result["jd_profile"]
    reqs, sentences = jd.requirements, profile.sentences
    sim = _similarity_matrix(reqs, sentences, encoder)
    rows = []
    if sim.size:
        best_line_per_req = sim.argmax(axis=1)
        supports = np.zeros(len(sentences), dtype=int)
        for r_idx, line_idx in enumerate(best_line_per_req):
            if sim[r_idx, line_idx] >= partial:
                supports[line_idx] += 1
        for i, line in enumerate(sentences):
            best_req = int(sim[:, i].argmax()) if sim.shape[0] else None
            rows.append({"Line": line,
                         "Supports": int(supports[i]),
                         "Best requirement": reqs[best_req].text if best_req is not None else "",
                         "Strength": float(sim[best_req, i]) if best_req is not None else 0.0})
    df = pd.DataFrame(rows)
    return df.sort_values(["Supports", "Strength"], ascending=False).reset_index(drop=True) if not df.empty else df


def dead_weight(leverage: pd.DataFrame, partial: float = PARTIAL) -> pd.DataFrame:
    """Lines that are the best evidence for nothing and match nothing closely.

    These are not bad lines — they may matter for a different role — but for
    *this* posting they are the cheapest place to find space.
    """
    if leverage.empty:
        return leverage
    return leverage[(leverage["Supports"] == 0) & (leverage["Strength"] < partial)].reset_index(drop=True)


def uncovered_requirements(result: dict, partial: float = PARTIAL) -> list[dict]:
    """Requirements whose best evidence is weak, hardest-hitting first
    (required before preferred, weakest before strongest)."""
    order = {"required": 0, "preferred": 1, "unspecified": 2}
    weak = [m for m in result["requirement_matches"] if m["similarity"] < MATCH]
    return sorted(weak, key=lambda m: (order.get(m["importance"], 3), m["similarity"]))


def score_draft(draft: str, result: dict, encoder, top_k: int = 5,
                target_req_id: int | None = None) -> dict:
    """Score a line the person has written against every requirement.

    The requirement the person chose to work on is always the first row, even if
    the draft does nothing for it — otherwise the answer to "did my rewrite help?"
    can drop off the bottom of the table.

    Returns:
        table    — requirement, the strength this draft reaches, the strength of
                   the evidence already in the CV, and the gain
        covered  — requirements this draft would lift to a strong match
        unsupported_skills — skills named in the draft that appear nowhere else
                   in the CV, so the interface can ask whether they are true
    """
    jd, profile = result["jd_profile"], result["resume_profile"]
    reqs = jd.requirements
    if not draft.strip() or not reqs:
        return {"table": pd.DataFrame(), "covered": [], "unsupported_skills": []}
    current = {m["req_id"]: m["similarity"] for m in result["requirement_matches"]}
    sims = _similarity_matrix(reqs, [draft.strip()], encoder)[:, 0]
    rows = []
    for r, new in zip(reqs, sims):
        old = current.get(r.req_id, 0.0)
        rows.append({"req_id": r.req_id, "Requirement": r.text, "Importance": r.importance,
                     "With this line": round(float(new), 2), "Best line today": round(float(old), 2),
                     "Gain": round(float(new - old), 2),
                     # "weaker" would imply the draft harms a requirement; a line that simply
                     # addresses something else is not damage, so say so plainly.
                     "Effect": ("covers it" if new >= MATCH > old else
                                "stronger" if new > old + 0.02 else
                                "no change" if abs(new - old) <= 0.02 else "addresses something else"),
                     "_covered": bool(new >= MATCH > old)})
    ranked = sorted(rows, key=lambda r: -r["Gain"])
    pinned = [r for r in rows if r["req_id"] == target_req_id]
    rest = [r for r in ranked if r["req_id"] != target_req_id][: max(0, top_k - len(pinned))]
    table = pd.DataFrame(pinned + rest)
    covered = [r["Requirement"] for r in rows if r["_covered"]]

    draft_skills = {c for c, *_ in find_skills(draft)}
    unsupported = sorted(draft_skills - set(profile.skills.skills))
    table = table.drop(columns=["_covered", "req_id"]) if not table.empty else table
    return {"table": table, "covered": covered, "unsupported_skills": unsupported,
            "target_effect": (pinned[0]["Effect"] if pinned else None)}


def coverage_summary(result: dict) -> dict:
    """Headline counts for the workbench header."""
    matches = result["requirement_matches"]
    if not matches:
        return {"total": 0, "strong": 0, "weak": 0, "required_weak": 0}
    strong = sum(1 for m in matches if m["similarity"] >= MATCH)
    weak = sum(1 for m in matches if m["similarity"] < PARTIAL)
    required_weak = sum(1 for m in matches
                        if m["importance"] == "required" and m["similarity"] < MATCH)
    return {"total": len(matches), "strong": strong, "weak": weak, "required_weak": required_weak}
