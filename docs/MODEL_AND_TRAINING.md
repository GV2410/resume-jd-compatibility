# Model and training

Everything about the models in this project: what they are, what data trained
them, how they were evaluated, what the evaluation found, and how to retrain
when better data exists.

There are two models. One is a **pretrained sentence encoder** used as-is for
meaning-based matching. The other is a **supervised relevance model** trained
here — and deliberately not shipped, for reasons this document sets out.

---

## 1. Model A — the sentence encoder (used in production)

| | |
|---|---|
| Model | `sentence-transformers/all-MiniLM-L6-v2` |
| Architecture | 6-layer MiniLM, 384-dimensional sentence embeddings |
| Format | ONNX, executed with ONNX Runtime (no PyTorch needed) |
| Licence | Apache-2.0 |
| Provenance | npm package `@xcidos/genesis-memory-model`, pinned upstream revision |
| Integrity | SHA-256 pinned in `src/config.py`, checked on download |
| Behaviour check | Reproduces the similarity matrix published in the sentence-transformers quickstart to 4 decimals (max deviation 8.6 × 10⁻⁹) |
| Trained by us? | No. Used as published, no fine-tuning |

**How it is used.** Text is tokenised into WordPieces, truncated at 256 tokens,
mean-pooled over the attention mask and L2-normalised, which reproduces
sentence-transformers' own encoding for this model. Similarity is cosine.

**The truncation problem, and what we do about it.** This model silently drops
everything beyond 256 word pieces. In our evaluation data, 92% of CVs and 100%
of postings exceeded that limit, so a whole-document embedding compared only the
openings of two documents. We measured the consequence (§4) and it was severe.
The product therefore matches **requirement to sentence**, where inputs are
short enough to be encoded whole, and offers chunked whole-document similarity
as a secondary signal. Verifying this yourself:

```python
from src.semantic_matcher import OnnxMiniLMEncoder
enc = OnnxMiniLMEncoder()
enc.token_length(open("cv.txt").read())   # untruncated length; > 256 means loss
```

---

## 2. Model B — the supervised relevance model (trained, not deployed)

### 2.1 Data

| | |
|---|---|
| Source | Vanetik, N. & Kogan, G. (2023), *Information* 14(8):468, doi:10.3390/info14080468 |
| Licence | GPL-3.0, downloaded at run time by `scripts/prepare_vanetik.py`, not redistributed |
| Content | 65 anonymised developer CVs; 5 US "software developer" postings (2019) |
| Labels | Two annotators ranked the 5 postings for each of CVs 1–30, following guidelines from a senior HR manager |
| Usable pairs | 30 × 5 = **150 labelled pairs** |

**Target.** `top2 = 1` when the two annotators' mean rank places that vacancy in
the CV's top two of five. Positive rate 54%.

**Label quality, measured not assumed.** Inter-annotator agreement was weak:
mean within-CV Spearman ρ = 0.18 (95% CI 0.01–0.37). One CV (number 5) received
exactly opposite rankings from the two annotators. Two of annotator 1's arrays
were not valid permutations. Annotator 1's ranks tracked the order the vacancies
appear in the file (ρ = 0.67; six of 30 rankings were exactly 1,2,3,4,5). All of
this is in `results/tables/vanetik_annotation_audit.csv` and the paper's §6.2.

### 2.2 Features

Pre-specified nested sets, so that each step isolates one question
(`src/models.py`):

| Set | Adds | Question it answers |
|---|---|---|
| M0 | skill coverage, required-skill coverage, key-term coverage | how far do keywords get you? |
| M1 | + TF-IDF cosine | does classic IR weighting add anything? |
| M2 | + whole-document SBERT (truncated, chunked) | does meaning at document level add anything? |
| M3 | + requirement-level SBERT (mean, min, max, weighted, required-only, responsibilities) | does finer granularity add anything? |
| M4 | + evidenced coverage, technical/soft coverage, experience, education, quantified achievements, section completeness, action-verb rate | does the structured profile add anything? |

All preprocessing — median imputation, missing-value indicators,
standardisation — sits inside the scikit-learn pipeline, so it is fitted on
training folds only and cannot leak.

Features are missing, never zero, when undefined: "the posting states no
experience requirement" is not "the candidate has zero years".

### 2.3 Training

- **Logistic regression**, L2, C = 1, not tuned (tuning on 150 pairs would
  overfit, and an untuned baseline is the honest comparison).
- **Random forest**, 500 trees, minimum leaf 5, for a non-linear comparison.
- Seed 42 everywhere; the full run reproduces byte-identically.

### 2.4 Validation design — the part that matters

This data is **crossed**: every CV is paired with every vacancy. Information can
leak through either dimension. The pre-specified scheme is **doubly held out**:
for each of five CV folds and each vacancy *v*, train on pairs whose CV is
outside the fold **and** whose vacancy is not *v*, then predict that fold's
pairs with vacancy *v*. No prediction comes from a model that saw the same CV or
the same vacancy.

To show why that matters, the same model was also evaluated under the two
schemes people normally use.

---

## 3. Results

**Table 1 — the same M4 logistic model under three validation schemes.**

| Split | Vacancy seen in training? | CV seen? | within-CV ρ (95% CI) | AUC |
|---|---|---|---|---|
| Random pairs | yes | yes | 0.33 (0.20, 0.47) | 0.63 |
| CV-grouped | yes | no | 0.34 (0.22, 0.47) | 0.60 |
| **Doubly held out** | **no** | **no** | **−0.26 (−0.40, −0.10)** | **0.41** |

Grouping by CV — the safeguard most people would consider sufficient — did not
remove the optimism, because the leak ran through the vacancy dimension.

**Table 2 — feature sets, doubly held out.**

| Features | LR ρ | LR AUC | RF ρ | RF AUC |
|---|---|---|---|---|
| M0 keyword | −0.00 | 0.52 | −0.15 | 0.46 |
| M1 + TF-IDF | 0.03 | 0.52 | −0.18 | 0.49 |
| M2 + whole-doc SBERT | −0.02 | 0.48 | −0.25 | 0.43 |
| M3 + requirement-level SBERT | −0.08 | 0.48 | −0.33 | 0.39 |
| M4 full | −0.26 | 0.41 | −0.30 | 0.39 |

No model beat chance on unseen vacancies. More features made it worse, which is
the signature of memorising the training vacancies.

**What the model actually learned.** SHAP analysis (exact closed-form for
logistic regression, verified additive to 1e-8) put `edu_meets` at the top with
mean |SHAP| = 0.90 log-odds. Only vacancies 1 and 2 state a degree requirement —
and those are the two vacancies annotators preferred. The feature and its
missing-value indicator therefore act as a vacancy identifier. The model also
gave near-duplicate similarity features opposite-signed coefficients (−0.87 and
+0.89), a collinearity signature. Importance rankings were moderately stable
across folds (mean pairwise Spearman 0.74).

**Unsupervised scorers, for context** (mean within-CV ρ with the human
consensus): a vacancy prior that ignores the CV entirely scored 0.55; TF-IDF
0.33; chunked whole-document SBERT 0.21; requirement-level SBERT −0.00;
truncated whole-document SBERT −0.44. After removing vacancy-level effects, no
scorer — and neither annotator pair — showed agreement on resume-specific fit.

---

## 4. Why the model is not in the product

A model whose held-out AUC is 0.41 is worse than a coin flip on postings it has
not seen. Presenting its output as a compatibility indicator would mislead
users, so:

- the bundle records `validated_for_deployment = False` plus its held-out
  metrics (`models/study1_m4_lr_bundle.joblib`);
- `pipeline.load_resources` refuses any bundle without that flag set to `True`
  and tells the user a model was found but not used;
- the product falls back to the transparent equal-weight indicator.

This decision reversed the frozen analysis plan, which had pre-specified
deploying M4. The reversal and its reason are recorded in
`paper/decision_log.md` D5. The gate is code, not a promise:

```python
bundle["validated_for_deployment"] = bool(m4["auc_top2"] > 0.5 and m4["rho_lo"] > 0)
```

---

## 5. Retraining when better data exists

The honest fix is better labels, not a better classifier. What is needed:
requirement-level human judgements across many postings and occupations, with
each CV used once, so that neither CV nor posting identity can be memorised.

```bash
# 1. sample pairs and generate blinded annotation sheets
python scripts/build_annotation_pool.py --inspect          # check column names first
python scripts/build_annotation_pool.py --families "Data Analyst,Python" --n-jds 60 --per-jd 8

# 2. annotate, following paper/annotation_guidelines.md (double-annotate >= 25%)

# 3. run the full pre-specified analysis on the adjudicated labels
python scripts/run_experiments.py \
    --pairs data/annotations/adjudicated_pairs.csv \
    --background data/interim/background_corpus.csv
```

`run_experiments.py` writes metrics, figures, a model bundle and a run manifest.
Use `--test-mode` to exercise the code path on any input; it writes to a
temporary directory and its numbers are meaningless by design.

**Targets before a model ships:** inter-annotator weighted κ ≥ 0.6; ≥ 400 pairs
across ≥ 40 postings and several occupations; doubly held-out AUC whose 95% CI
excludes 0.5; calibration checked with a reliability curve; SHAP rank stability
≥ 0.7. If those hold, flip `validated_for_deployment` and the product picks the
model up with no other change.

**Threshold calibration** is separate and cheaper: the requirement-level
annotation sheet feeds `evaluation.calibrate_requirement_thresholds`, which grid-
searches the two cut-points that best reproduce Met/Partial/Unmet judgements.
Replace the provisional 0.45 / 0.60 in `src/config.py`, record it in the
decision log, and the "match strength" bands become "met / partially met /
unmet" in the interface.

---

## 6. Monitoring after deployment

Log per check, without storing CV text: which components applied, indicator,
number of requirements parsed, share with no evidence, encoder mode, latency,
and any parse warning. Watch for drift in the share of postings that fail
segmentation and in the distribution of indicators; both change when the mix of
postings changes. Sample a handful of checks a week and read the evidence ledger
by hand — this is the cheapest way to catch extraction regressions.

---

## 7. Reproducing everything in this document

```bash
python scripts/fetch_minilm.py       # encoder + reference check
python scripts/prepare_vanetik.py    # data
python scripts/run_study1.py         # ~2.5 min: all tables and figures
python scripts/run_study1_posthoc.py # the vacancy-adjusted analysis
```

Outputs land in `results/tables/`, `results/figures/` and
`results/metrics/study1_summary.json`, which records the environment, seeds and
the encoder hash used for the run.
