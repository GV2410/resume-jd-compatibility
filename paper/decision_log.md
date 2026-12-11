# Decision log

Every methodological decision that could change a result, with its reason.
Entries are never deleted; superseded decisions are marked as such.

## D0 — Redesign of the original PRD (before any data work)

| # | Original PRD | Changed to | Reason |
|---|---|---|---|
| 1 | Target = "match score above threshold" proxy | Blinded human relevance judgements | The proxy is circular: a model would re-learn the threshold and SHAP would recover the formula |
| 2 | Before/after test scored by the tool itself | Blinded external raters, random order | Same circularity; the tool can be gamed by listing skills (observed in the MVP re-check test) |
| 3 | Fixed weights 40/25/15/20 | Weighting as an experiment: equal vs expert (pre-specified) vs learned | The weights were arbitrary |
| 4 | Whole-document embeddings only | Requirement-level matching, whole-document kept as baseline | MiniLM truncates at 256 word pieces |
| 5 | Independent t-tests | Cluster-aware inference (GEE, CMH, within-group permutation, cluster bootstrap), Holm | Pairs sharing a JD or CV are not independent |
| 6 | Bivariate correlations | Nested models M0 → M4 | To test incremental value |
| 7 | Random train/test split | Grouped (and, in Study 1, doubly held-out) splits | Document reuse leaks information |
| 8 | TF-IDF fitted per pair | Background-corpus IDF | A two-document IDF is degenerate |
| 9 | Skill extraction assumed correct | Evaluated against a gold set (RQ1) | Downstream features depend on it |
| 10 | "ATS score" / "shortlisting probability" | "Compatibility indicator" | No outcome data supports a probability claim |
| 11 | Company-review synthesis from scraped reviews | Interview topics derived from the JD text | Provenance, terms of service, scope |
| 12 | 5–10 user-study participants | 10–15, SUS + task success, exploratory | Minimum for a meaningful SUS estimate |
| 13 | SHAP presented as the explanation | Evidence layer + model layer, stability check, non-causal wording | SHAP explains the model, not relevance |

## D1 — 2026-09-22 — Study 1 data source

Hugging Face is unreachable from the development sandbox, so the planned primary
pool (Djinni) cannot be used today. Study 1 uses the Vanetik & Kogan (2023)
human-ranked dataset from GitHub (GPL-3.0; downloaded at run time, not
redistributed). The Djinni pool remains the plan for the larger annotation study.

## D2 — 2026-09-22 — Sentence encoder source

The all-MiniLM-L6-v2 ONNX export is taken from the npm package
`@xcidos/genesis-memory-model` (Apache-2.0 redistribution of the model, pinned
upstream revision). Accepted only after it reproduced the similarity matrix in
the sentence-transformers quickstart to 4 decimals. The int8 Xenova export was
rejected because it deviates by up to 0.028. SHA-256 recorded in `src/config.py`.

## D3 — 2026-09-22 — Clarifications to the Study 1 plan (recorded before any result was computed)

1. **Constant scores within a CV** (e.g. a coverage score identical for all five
   vacancies) count as ρ = 0, the expected value of a random ordering, so a
   scorer is not rewarded for abstaining. CVs with fewer than three non-missing
   scores are excluded for that scorer; `n_cv` is reported.
2. **Top-1 ties.** When several vacancies share the top score, credit is the share
   of them that humans ranked first.
3. **Added exploratory analysis:** the M4 logistic model is also evaluated under
   a naive random pair split and a CV-grouped split, to measure the optimism
   that leakage would introduce. Labelled exploratory.
4. **Bootstrap p-values** have a floor of 1/2000 (the resolution of 2,000
   resamples) and are reported as p < 0.001 when at the floor.
5. **Reference date** for "now/present" in CVs: 2023-06-01 (the dataset
   predates the paper's June 2023 submission).

## D4 — 2026-09-22 — Post-hoc analysis added AFTER seeing Study 1 results (exploratory)

Seen before this decision: every content-based scorer falls below the vacancy
prior; annotator 1's ranks correlate with vacancy file order (mean ρ = 0.67);
TF-IDF's mean score is highest for the humans' preferred vacancy.
Added (post hoc, exploratory, not part of the confirmatory family):
**vacancy-adjusted agreement** — each score is centred on its vacancy mean across
the 30 CVs, the human relevance is centred on the leave-one-CV-out vacancy mean,
and within-CV Spearman ρ is computed on the residuals. It asks whether a scorer
captures resume-specific fit beyond stable vacancy-level preferences. The same
adjustment is applied to the inter-annotator comparison. Script:
`scripts/run_study1_posthoc.py`. No confirmatory result is changed or re-run.

## D5 — 2026-09-22 — Deviation from the plan: the Study 1 model is NOT deployed

The frozen plan said the M4_full logistic model trained on all 150 pairs would
power the MVP's overall indicator. Its doubly held-out evaluation gave
within-CV ρ = −0.26 and ROC-AUC = 0.41 (below chance), and the post-hoc analysis
found no resume-specific signal that either humans or scorers agree on. Showing
its output to users as a compatibility indicator would be misleading.
Decision: the model is saved as a research artefact
(`models/study1_m4_lr_bundle.joblib`, `validated_for_deployment = False`), and the
pipeline refuses bundles without that flag set to True. The MVP keeps the
transparent equal-weight component indicator and the evidence layer. Likewise the
Study 1 TF-IDF vectorizer (70 software-development documents) is saved as
`models/study1_tfidf.joblib` and not loaded by the app, because its restricted
vocabulary would silently drop terms from JDs in other domains.

## D6 — 2026-09-22 — Clerical corrections (no analysis changed)

- `00_research_design.md` referred to `scripts/audit_hf_fit.py`; the script is
  `scripts/audit_dataset.py`. Filename corrected.
- Paper draft fact-check against `results/`: the taxonomy has 175 (not 185)
  canonical skills; the JD parser left 57–71% (not 57–68%) of vacancy sentences
  unassigned; the explanation of the negative required-skill-coverage result was
  corrected to the per-vacancy means (V1 0.11, V5 0.48).

## D7 — 2026-12-11 — Interpretive qualification of the vacancy prior

The Study 1 vacancy prior is computed from human rankings on the other CVs. It
contains no CV content for the CV being scored, but it is not independent of the
human reference labels and is not available as a deployable matching method.
It is retained as a diagnostic control for stable vacancy-level preference.
Accordingly, its higher agreement shows that the content-based scorers did not
add ranking agreement beyond this diagnostic on the fixed five-vacancy dataset;
it does not prove that resume-specific fit is absent, nor does failing to beat the
prior establish that no such signal exists. This qualification changes no scores,
models, hypotheses, bootstrap procedure or confirmatory tests. The vacancy-
adjusted analysis remains explicitly post hoc and exploratory.
