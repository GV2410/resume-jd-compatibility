# Research design and frozen analysis plan

**Plan frozen:** 2026-09-22, before any Study 1 feature or score was computed on the
Vanetik & Kogan annotations. Any later deviation is logged in `decision_log.md`
with its reason, and reported in the paper as a deviation.

## Title

Does Semantic Matching Add Value Beyond Keywords? A Leakage-Aware, Explainable
Evaluation of Requirement-Level Resume–Job Description Compatibility

## Contribution (framed honestly)

The techniques used (dictionary skill extraction, TF-IDF, Sentence-BERT, logistic
regression, SHAP) are established. The contribution is (a) an evaluation that
controls for the confounds that make resume–JD results look better than they are,
(b) a direct comparison of matching *granularity* (whole-document vs
requirement-level) against human judgements, and (c) an evidence-first,
explainable compatibility report whose recommendations never suggest claiming
skills the candidate lacks.

## Research questions

- **RQ1** How accurately does the pipeline extract skills, experience and
  education? *(needs the gold set — Study 2, pending)*
- **RQ2** Do semantic representations, and requirement-level matching in
  particular, agree with human relevance judgements better than lexical ones?
- **RQ3** Which compatibility features are associated with human judgements once
  the grouping structure is accounted for?
- **RQ4** Does a supervised combination of features add value over the best
  single unsupervised score on held-out data?
- **RQ5** Do explanations and gap flags agree with human judgement, and is the
  tool usable? *(needs requirement-level annotation and the user study — pending)*

## Study 1 — human-ranked vacancy–resume data (this plan)

**Data.** Vanetik & Kogan (2023), GPL-3.0: 5 software-developer vacancies, 65
anonymised CVs, two annotators who ranked the 5 vacancies for each of CVs 1–30
following guidelines from a senior HR manager. Downloaded at run time, not
redistributed.

**Label interpretation (primary).** Array element *k* is the rank given to vacancy
*k* (1 = most relevant). This is the reading consistent with the authors'
procedure of averaging rank arrays per resume. Repeated values are treated as
ties. **Sensitivity analysis:** the alternative reading (arrays list vacancy
indices best-first), under which the two arrays containing duplicates
(annotator 1, CVs 9 and 28) are invalid and those CV–annotator rankings are
dropped.

**Reference ranking.** Per CV, the mean of the two annotators' ranks. Relevance
for ranking metrics = −(mean rank).

**Unit of analysis.** The CV. Consensus-based rank-correlation metrics are
computed within each CV (5 vacancies) and averaged over the 29 CVs with a
non-constant consensus ranking. CV 5 is excluded from these correlations because
the annotators' exactly opposite rankings produce a constant mean-rank vector.
The alternative label-reading sensitivity analysis retains 30 CVs. CIs are
percentile bootstrap over the applicable CVs (2,000 resamples, seed 42). Results
are conditional on these 5 vacancies; with only 5 vacancies, generalisation to
other vacancies is not claimed.

**Scorers compared (all unsupervised, pre-specified).**

| id | score | family |
|---|---|---|
| S1 | skill_coverage | keyword |
| S2 | required_skill_coverage | keyword |
| S3 | important_keyword_coverage | keyword |
| S4 | tfidf_sim (word 1–2-gram) | lexical |
| S5 | BM25 (resume as query, vacancies as collection) | lexical |
| S6 | character 3–5-gram TF-IDF cosine | lexical |
| S7 | sbert_doc_trunc | semantic, whole-document |
| S8 | sbert_doc_chunked | semantic, whole-document |
| S9 | req_sim_mean | semantic, requirement-level |
| S10 | req_sim_weighted | semantic, requirement-level |
| S11 | equal-weight component indicator | combined |
| S12 | expert-weight component indicator | combined |

TF-IDF IDF is estimated on all 65 CVs and 5 vacancies (collection statistics
only; no labels are used).

**Controls.**
- *Human ceiling:* within-CV Spearman between annotator 1 and annotator 2.
- *Vacancy prior (LOO):* each vacancy scored by its mean human rank on the other
  29 CVs. It uses no CV content, so any scorer that does not beat it has not
  shown resume-specific matching.
- *Random:* expected within-CV Spearman of a random ranking is 0.

**Primary metric.** Mean within-CV Spearman ρ between score and relevance.
**Secondary.** Mean nDCG@3 (gain = 6 − mean rank); top-1 agreement (the scorer's
top vacancy is among the humans' top-ranked vacancies, ties included).

**Confirmatory hypotheses (Holm-adjusted as one family, α = 0.05, two-sided,
paired cluster bootstrap over CVs).**
- **H2a** S10 (requirement-level) vs S7 (whole-document truncated): Δρ ≠ 0.
- **H2b** S10 vs S4 (TF-IDF): Δρ ≠ 0.
- **H2c** S8 (chunked) vs S7 (truncated): Δρ ≠ 0.
- **H2d** S10 vs vacancy prior (LOO): Δρ ≠ 0.

All other comparisons are exploratory and labelled as such.

**Supervised models (RQ4, exploratory given n = 150 pairs).**
The supervised binary task retains all 30 annotated CVs and 150 CV–vacancy
pairs: CV 5's constant consensus ranking still defines valid top-two labels
(all five vacancies are non-top-two), even though that CV cannot contribute to
within-CV rank correlation. Binary target: consensus mean rank ≤ 2 (the vacancy
is among the humans' top two).
Feature sets M0–M4 as defined in `src/models.py`. Doubly held-out prediction:
for each of 5 CV folds and each vacancy *v*, the model is trained on pairs whose
CV is outside the fold **and** whose vacancy is not *v*, then predicts the fold's
pairs with vacancy *v*. No prediction ever comes from a model that saw the same
CV or the same vacancy. Evaluated by mean within-CV Spearman of the out-of-fold
probabilities and pair-level ROC-AUC for the top-two label. Logistic regression
(pre-specified primary) and random forest.

**Deployed model (for the MVP).** M4_full logistic regression fitted on all 150
labelled pairs — chosen *a priori*, not by its cross-validated rank. Its model
card states the training data (5 software-developer vacancies) and that its
output is a relevance score for similar roles, not a hiring probability.

**Explainability.** Exact linear SHAP (log-odds). Stability: mean pairwise
Spearman correlation of mean |SHAP| rankings across the 5 CV-fold models.

**Diagnostics reported regardless of outcome.** Share of CVs and vacancies that
exceed MiniLM's 256-token limit; parse and section-detection warnings; the
distribution of human rank ties.

## Study 2 — gold-standard extraction and requirement annotation (pending)

60–100 documents double-annotated for skills (canonical names), years of
experience and highest degree, plus Met / Partial / Unmet labels for JD
requirements on a subset of pairs (`paper/annotation_guidelines.md`). Outputs:
RQ1 P/R/F1 with bootstrap CIs, calibrated similarity thresholds (replacing the
provisional 0.45 / 0.60), and RQ5 gap-flag precision and recall.

## Study 3 — benchmark with third-party labels (to run locally)

cnamuangtoun/resume-job-description-fit (Hugging Face; label provenance
undocumented). Run `scripts/audit_dataset.py` for the reuse and split-overlap
audit, then the same feature and model code with JD-grouped folds. Reported as a
secondary benchmark only.

## Study 4 — usability study (pending)

10–15 participants, System Usability Scale plus task success on three tasks.
Exploratory; no inferential claims.
