---
title: "Does Semantic Matching Add Value Beyond Keywords? A Leakage-Aware, Explainable Evaluation of Resume–Job Description Compatibility"
author: "[Author name], B.Sc. Data Science, [Institution], Mumbai, India"
date: "Draft v1 — 22 September 2026"
---

# Abstract

Resume–job description (JD) matching tools increasingly replace keyword overlap with sentence embeddings and report the result as a single "ATS score". We ask whether such scores agree with human judgement once confounds common in this area are controlled. On a public dataset in which two annotators ranked five software-developer vacancies for each of 30 CVs (150 pairs), we compared twelve pre-specified unsupervised scorers against the human consensus; consensus-based within-CV correlations use 29 CVs because one CV has a constant consensus ranking: keyword coverage, TF-IDF, BM25, character n-grams, whole-document Sentence-BERT (truncated and chunked) and requirement-level Sentence-BERT. A leave-one-out vacancy prior, constructed from the other CVs' human rankings and using no CV content, served as a diagnostic control rather than a deployable matcher. It agreed with the consensus more (mean within-CV Spearman ρ = 0.55, 95% CI 0.45–0.64) than every content-based scorer; the best, TF-IDF, reached ρ = 0.33 (0.19–0.47). Truncation at MiniLM's 256-word-piece limit, which affected 92% of CVs and every vacancy, reversed the direction of agreement (ρ = −0.44); chunked embedding restored it (ρ = 0.21; Δ = 0.65, Holm-adjusted p = 0.002). Requirement-level matching did not outperform TF-IDF (Δ = −0.33, p = 0.008). A logistic model appeared useful under random and CV-grouped validation (ρ ≈ 0.33) but performed below chance when the test vacancy was also held out (ρ = −0.26, AUC = 0.41); SHAP values were consistent with reliance on vacancy identity. In a post-hoc vacancy-adjusted analysis, estimates for most scorers and for inter-annotator agreement were close to zero, but the results were inconclusive rather than evidence that resume-specific fit cannot be measured. We release the pipeline, the evaluation protocol, and an explainable tool built on the findings: it matches at requirement level, quotes the CV line that supports each requirement, and — instead of generating replacement text — measures what a candidate's own draft line would add, flagging any skill it claims that appears nowhere else in the CV.

**Index Terms** — resume–job matching, sentence embeddings, evaluation methodology, data leakage, explainable AI, SHAP.

# 1. Introduction

Job seekers routinely tailor their resumes to individual job descriptions, and a growing number of tools promise to help by scoring how well a resume "matches" a JD. Early tools counted shared keywords. Newer ones embed both documents with a pretrained transformer and report their cosine similarity, often labelled an applicant-tracking-system (ATS) score, sometimes with advice on which terms to add [1]. The appeal of semantic matching is intuitive: "built dashboards in Power BI" and "experience with BI reporting tools" share few words but much meaning.

Whether semantic scores are *better* is an empirical question, and answering it is harder than it looks. Three problems recur. First, evaluations are often small or circular: a score is judged against a label derived from the same score, or against a handful of hand-picked examples [1]. Second, resume–JD data have a crossed structure — each CV is compared with several JDs and each JD with several CVs — so pairs are not independent, and properties of a JD (its length, its vocabulary, its general attractiveness) can move every score involving it. Third, popular sentence encoders such as all-MiniLM-L6-v2 silently truncate input beyond 256 word pieces [10], while resumes and JDs are usually longer than that.

This paper builds a resume–JD compatibility pipeline and evaluates it with these problems in mind. The techniques we use are established; our contribution is the evaluation and the way the system presents its evidence. Specifically:

1. **An evidence-first compatibility pipeline and tool.** Skills are extracted with the sentence that supports them; each JD requirement is paired with the resume line that best supports it; the compatibility report separates what the evidence shows from what a model infers; and recommendations are phrased so that they never suggest claiming skills the candidate lacks.
2. **A pre-specified, confound-aware evaluation** against human rankings, with a leave-one-out *vacancy prior* that uses no CV content and an inter-annotator reference.
3. **Three empirical findings** on this human-ranked dataset: a diagnostic vacancy prior outperformed every content-based scorer; truncation reversed the direction of semantic agreement; and CV-grouped validation overstated performance relative to doubly held-out validation that also withheld vacancies.
4. **An honest negative result** for requirement-level matching as implemented, and a deployment gate that kept an invalid model out of the tool.

We address five research questions. RQ1: how accurately are skills, experience and education extracted? RQ2: do semantic representations, and requirement-level matching in particular, agree with human judgements better than lexical ones? RQ3: which features are associated with human judgements once grouping is accounted for? RQ4: does a supervised combination add value on held-out data? RQ5: do explanations and gap flags agree with human judgement, and is the tool usable? This draft reports Study 1, which answers RQ2–RQ4 on human-ranked data; RQ1 and RQ5 require annotation and a user study that are in progress (Section 6.7).

# 2. Related Work

**Lexical and rule-based matching.** Keyword and rule-based matching compares vocabulary drawn from resumes and JDs, often via taxonomies of skills; it is transparent but brittle to synonyms [2]. Information-retrieval weighting schemes such as TF-IDF [6] and Okapi BM25 [7] remain strong baselines for resume ranking [2].

**Skill extraction.** Extracting skills from free text is a task in its own right. Bhola et al. [26] treat it as extreme multi-label classification over a fixed inventory and report that job descriptions routinely omit skills that are in fact required. Zhang et al. [27] release SkillSpan, 14.5K sentences with expert span annotations for hard and soft skills, together with annotation guidelines, and show that domain-adapted encoders outperform general ones. Our dictionary matcher is weaker than either but transparent and auditable, which matters for a tool whose output a candidate must be able to check; the gold-set evaluation in Study 2 is designed to quantify that trade-off.

**Learned and semantic matching.** Supervised person–job fit models learn joint representations of candidates and jobs from historical application data [3], [4], and learning-to-match approaches have been applied to job offers and profiles [5]. Sentence-BERT [8] made sentence embeddings cheap to compare with cosine similarity, and distilled encoders such as MiniLM [9] are widely used in lightweight tools; the all-MiniLM-L6-v2 model truncates inputs longer than 256 word pieces [10]. Encoder choice is not neutral: MTEB [28] shows that no single embedding model leads across tasks, so a model that performs well on semantic textual similarity need not transfer to resume–vacancy matching — one reason we report the encoder's behaviour on our task rather than citing its benchmark position.

**The reference system.** Hussin, Suparman and Rushdan [1] describe a progressive web application with recruiter and job-seeker modules that extracts skills with a dictionary and spaCy, embeds whole resumes and JDs with all-MiniLM-L6-v2, and reports cosine similarity, with TF-IDF as a fallback. Its evaluation comprises a pre-development survey, user-acceptance tests, a directional check on three resume–JD pairs and skill-extraction accuracy on five resumes. It does not compare TF-IDF with the embedding model, apply inferential statistics or discuss truncation. These omissions motivate our design rather than serve as criticism of a system built for a different purpose.

**Human-ranked data.** Vanetik and Kogan [2] released 65 anonymised developer CVs and five vacancies, with two annotators ranking the vacancies for 30 CVs under guidelines from a senior HR manager. Their unsupervised vector-matching method found character n-gram representations with L1 distance strongest, and reported Spearman correlations between 0.21 and 0.58 for sentence-embedding variants (their Table A4). We use their data but not their method.

**Annotation quality.** Agreement statistics are the usual guard on subjective labels, and Artstein and Poesio [29] set out both how to compute them and how to read them: a coefficient is only interpretable alongside the annotation scheme and the number of categories. Our re-analysis of a published resume-ranking dataset (§6.2) is an applied case of that advice.

**Evaluation and leakage.** Leakage — information in the training data that would not be available at prediction time — inflates reported performance [11], and has been documented across many applied machine-learning fields [12]. In crossed designs it can enter through either dimension of the data, which is the case we examine.

**Explanations and fairness.** SHAP attributes a model's prediction to its inputs [13], with efficient exact computation for tree ensembles [14]; attributions describe the model, not the world. Algorithmic hiring raises fairness and accountability concerns that make claims about validity especially consequential [15].

**Gap.** Table 1 summarises how the two closest works and this study address the evaluation issues above, as reported in each paper.

**Table 1.** Evaluation practices (as reported).

| Aspect | Hussin et al. [1] | Vanetik & Kogan [2] | This work |
|---|---|---|---|
| Human reference standard | No (3 pairs, directional) | Yes (2 annotators, 30 CVs) | Yes (reuses [2]) |
| Control for item-level (vacancy) preference | Not reported | Not reported | Yes (LOO vacancy prior) |
| Encoder truncation analysed | No | Not reported | Yes |
| Grouped / doubly held-out validation | n/a | n/a (unsupervised) | Yes |
| Confidence intervals and multiplicity control | No | Partial (one pairwise test) | Yes |
| Evidence-linked explanations | Matched/missing lists | No | Yes |
| Recommendations constrained to truthful edits | Not stated | n/a | Yes |

# 3. Methodology

## 3.1 Pipeline overview

The pipeline turns a resume and a JD into (i) extracted, correctable facts; (ii) similarity features at several granularities; (iii) interpretable component scores; (iv) a gap report linking each JD requirement to resume evidence; and (v) prioritised, truthful recommendations. The same functions (`src/`) serve the research scripts and the tool, so reported numbers and user-facing numbers come from identical code.

## 3.2 Text extraction and preprocessing

PDF text is extracted with pdfplumber and DOCX text (including tables) with python-docx; image-only PDFs are detected and reported. Text is Unicode-normalised, ligatures and bullet glyphs are repaired, and section headers glued to adjacent words by lossy extraction are split. E-mail addresses, URLs and phone numbers (10–15 digits, so year ranges are preserved) are masked, as is a probable name on the first line. Text passed to the sentence encoder keeps its case and stopwords; lowercasing and stopword removal are applied only to the lexical path. Resumes are split into sections using a dictionary of header aliases, and into sentence-like units (bullets, lines, sentences).

## 3.3 Information extraction

**Skills** are matched against a curated taxonomy of 175 canonical skills with aliases (longest match first, no overlaps). Short or ambiguous forms are handled explicitly: "C" does not match inside "C++", "R" does not match "R&D", and "Excel" is case-sensitive so that "excel in" is ignored. Each mention records its sentence and section; a skill mentioned only in a skills list is flagged *listed only*. **Experience** is estimated from date ranges in the experience section, merging overlaps, with stated "N+ years" as a fallback. **Education** is the highest degree level detected (diploma, bachelor, master, doctorate).

**JD parsing** labels each sentence as requirement, responsibility, boilerplate or other, and as required, preferred or unspecified, from section headers and cue words ("must", "is a plus"). A skill's importance is the strongest importance of any requirement that mentions it.

## 3.4 Lexical matching

TF-IDF cosine similarity uses word unigrams and bigrams with sublinear term frequency; IDF is estimated on a background corpus rather than on the pair being scored. We also compute character 3–5-gram TF-IDF cosine and Okapi BM25 (k₁ = 1.5, b = 0.75) [7], with the resume as query and the vacancies as the collection.

## 3.5 Semantic matching at three granularities

Let *e(·)* denote the L2-normalised all-MiniLM-L6-v2 embedding (mean pooling over tokens).

- **Whole-document, truncated:** cos(*e*(R), *e*(J)), where the encoder keeps the first 256 word pieces.
- **Whole-document, chunked:** each document is split into 150-word chunks, the chunk embeddings are averaged and re-normalised, and the cosine is taken.
- **Requirement-level:** for each JD requirement *r*ⱼ and resume units *u*ᵢ, *s*ⱼ = maxᵢ cos(*e*(*r*ⱼ), *e*(*u*ᵢ)), and the unit achieving the maximum is shown to the user as evidence. Aggregates are the mean of *s*ⱼ and a weighted mean with pre-specified weights (2 for required, 1 otherwise).

## 3.6 Features and component scores

Features are grouped as skill coverage (overall, required, preferred, technical, soft, evidenced), similarity (Sections 3.4–3.5), experience (meets requirement, ratio capped at 1), education (meets requirement), keyword coverage of the JD's top terms, and resume structure (section completeness, quantified achievements, action-verb rate). Undefined values — for example, experience when the JD states no requirement — are missing rather than zero. A guard rejects any feature whose name matches a list of protected or proxy attributes (e.g. age, gender, name, location).

Five interpretable components (0–100) summarise the features: skill match, requirement evidence (share of requirements whose best evidence exceeds a provisional threshold), experience match, education match and keyword match. The tool's indicator is their equal-weight mean over the components that apply. It is labelled a compatibility indicator for the given JD, not a probability of being shortlisted.

## 3.7 Evaluation design (Study 1)

The analysis plan was written and time-stamped before any Study 1 result was computed (`paper/00_research_design.md`); deviations and post-hoc analyses are logged in `paper/decision_log.md` and labelled as such here.

**Reference ranking.** For each CV, the two annotators' ranks of the five vacancies are averaged. Following the dataset authors' averaging procedure, array position *k* is read as vacancy *k*'s rank, with repeated values treated as ties; the alternative reading (arrays list vacancies best-first) is a sensitivity analysis.

**Unit of analysis.** Metrics are computed within each CV over its five vacancies and averaged across eligible CVs, so CV-level differences (length, seniority) cannot inflate agreement. For the primary consensus-based rank metrics, 29 CVs are eligible: CV 5 has a constant mean-rank vector because the annotators gave exactly opposite rankings, so its within-CV Spearman correlation is undefined. The alternative label-reading sensitivity analysis reports 30 CVs. The primary metric is mean within-CV Spearman ρ; secondary metrics are nDCG@3 [19] with gain 6 − (mean rank), and top-1 agreement. Confidence intervals are percentile bootstraps over the applicable CVs [17] (2,000 resamples).

**Controls.** The *vacancy prior* scores each vacancy by its mean human rank on the other 29 CVs. It uses no CV content, but it does use human rankings from the other CVs; it is therefore a diagnostic benchmark for stable vacancy-level preference, not a deployable matching method. On this fixed dataset, a content-based scorer that does not outperform this prior has not demonstrated added resume-specific ranking value. The *inter-annotator* reference is the within-CV Spearman correlation between the two annotators.

**Confirmatory hypotheses.** Four paired comparisons of mean within-CV ρ, tested by paired bootstrap over CVs, two-sided, with Holm's correction [18] across the family: H2a requirement-level (weighted) vs whole-document truncated; H2b requirement-level vs TF-IDF; H2c chunked vs truncated; H2d requirement-level vs the vacancy prior.

## 3.8 Supervised models and split schemes

Nested feature sets M0 (keyword coverage) → M1 (+TF-IDF) → M2 (+whole-document SBERT) → M3 (+requirement-level SBERT, replacing M2's additions) → M4 (+experience, education, structure) were pre-specified. The binary target is 1 when the consensus rank places the vacancy in the CV's top two. This supervised task retains all 30 CVs and 150 pairs: CV 5's constant consensus ranking still defines valid labels (all five vacancies are non-top-two), even though it is excluded from within-CV rank correlations. Models are L2-regularised logistic regression (C = 1) and random forests (500 trees, minimum leaf size 5) [22] within scikit-learn pipelines [20], with median imputation, missing-value indicators and standardisation fitted on training folds only.

The pre-specified scheme is **doubly held out**: for each of five CV folds and each vacancy *v*, a model is trained on pairs whose CV is outside the fold *and* whose vacancy is not *v*, then predicts the fold's pairs with vacancy *v*. As an exploratory comparison (logged before results), the M4 logistic model is also evaluated under a naive random pair split and a CV-grouped split.

## 3.9 Explanations and recommendations

For logistic regression, SHAP values under the interventional assumption have the closed form β̂ⱼ(zⱼ − E[zⱼ]) in log-odds [13]; we compute them exactly (verified additive to 10⁻⁸) and report their stability as the mean pairwise Spearman correlation of feature-importance rankings across five CV-fold models. Recommendations are rule-based and derived from the gap report, not from the model. Every item that concerns a missing skill says: if you have used it, describe where and how; if you have not, treat it as a learning goal rather than adding it to the resume.

# 4. System Design

The tool is a Streamlit application organised as one guided path — *add your CV*, *add the job ad*, *read your report* — because an interface that asks a user to choose an analysis before anything has been analysed imposes a decision they cannot yet make. Each step has a single primary action and shows what was extracted so it can be corrected. The report opens with a plain-language verdict and an impact-ranked list of what to fix, followed by the *requirement–evidence ledger* that pairs every requirement with the CV line that best supports it, the skill and alignment summaries, the line workbench (below), a re-check of an edited CV, and a PDF export.

**The line workbench.** Competing tools generate replacement text with a language model. That produces fluent claims a candidate may not be able to defend, and it gives no account of why the replacement is better. We invert the interaction: the candidate writes, and the system measures. From the same requirement × sentence similarity matrix the report already computes, the workbench reports (i) *leverage* — how many requirements each existing CV line is the best evidence for; (ii) *dead weight* — lines that are the best evidence for nothing and match nothing closely, which identifies where space can be found for what is missing; and (iii) *what a rewrite buys* — for a draft line the candidate types, the similarity it reaches for every requirement against the strongest evidence already present, with the requirement under work pinned first. A draft that names a skill appearing nowhere else in the CV raises an explicit warning. This keeps generation out of the loop entirely, which is what makes the truthfulness constraint enforceable rather than aspirational.

Three design rules follow from the evaluation. First, the requirement-level thresholds are provisional until calibrated against human requirement judgements (Study 2), so the ledger reports *match strength* and quotes the evidence rather than asserting that a requirement is met or missing. Second, a trained model is used only if its bundle records `validated_for_deployment = True`, which requires above-chance held-out performance; the Study 1 model failed this gate (Section 6.5) and is not used. Third, the re-check screen warns when newly listed skills lack supporting lines: in testing, listing two unsupported tools raised the skill component of a sample resume by 23 points, illustrating how easily a self-scored indicator can be gamed. Resumes are processed in memory and not stored.

# 5. Experimental Setup

Experiments ran on CPU (Python 3.12.3, NumPy 2.4.4, pandas 3.0.2, scikit-learn 1.8, statsmodels 0.15 [21]). The sentence encoder is an ONNX export of all-MiniLM-L6-v2 run with ONNX Runtime; before use it was required to reproduce the similarity matrix published in the sentence-transformers documentation [25] to four decimal places (maximum deviation 8.6 × 10⁻⁹), and its SHA-256 is recorded in the repository. Word TF-IDF IDF was estimated on all 65 CVs and five vacancies (collection statistics; no labels used). "Present" in CV date ranges was resolved to 1 June 2023, before the dataset's publication. All random procedures use seed 42. The full Study 1 run takes about 2.5 minutes and is reproduced by `scripts/prepare_vanetik.py`, `scripts/run_study1.py` and `scripts/run_study1_posthoc.py`.

# 6. Results

## 6.1 Data and diagnostics

The dataset contains 65 CVs and five US software-developer vacancies; 30 CVs have rankings from both annotators, giving 150 labelled pairs. Two of annotator 1's 30 arrays are not permutations (CVs 9 and 28), so they contain ties under the primary reading and are dropped under the alternative. For CV 5 the annotators gave exactly opposite rankings, so the consensus is constant and uninformative. It is excluded from consensus-based within-CV rank correlations, which therefore use 29 CVs and 145 pairs; it remains in the supervised top-two classification task, where its five labels are all non-top-two.

Documents are long relative to the encoder's limit (Fig. 1): median CV length is 516 word pieces (maximum 1,182), 92% of CVs exceed 256, and all five vacancies do (415–1,092). Each vacancy is stored as a single line, so its section headers appear mid-line; the JD parser left 57–71% of vacancy sentences unassigned and used 5–11 requirement units per vacancy. Section headers were detected for experience in 69% of CVs, education in 75% and skills in 54% (detection rates; accuracy requires the gold set of Study 2).

![Fig. 1. Token lengths of CVs and vacancies before truncation; the vertical line marks MiniLM's 256-token limit.](../results/figures/fig_token_lengths.png)

## 6.2 How consistent are the human rankings?

The two annotators agreed only weakly: mean within-CV Spearman ρ = 0.18 (95% CI 0.01–0.37). Rankings also depended strongly on the vacancy (Fig. 2). Mean consensus ranks ran from 2.37 for vacancy 1 to 4.22 for vacancy 5, in the same order as the vacancies appear in the file. Annotator 1's ranks correlated with that file order (mean within-CV ρ = 0.67), and six of their 30 rankings were exactly [1, 2, 3, 4, 5]; the corresponding values for annotator 2 were 0.22 and one. The dataset does not record the order in which vacancies were shown, so a presentation-order effect cannot be distinguished from genuine agreement on which vacancies are more attractive.

![Fig. 2. Consensus rank received by each vacancy across the 30 annotated CVs.](../results/figures/fig_vacancy_prior.png)

## 6.3 Agreement of each scorer with the human consensus (RQ2)

Table 2 and Fig. 3 report each scorer's agreement. The vacancy prior, which ignores CV content but uses other CVs' human rankings, agreed with the consensus more than every content-based scorer (ρ = 0.55). Among content-based scorers, word TF-IDF was best (ρ = 0.33), followed by the equal-weight indicator, chunked SBERT and character n-grams. Truncated whole-document SBERT agreed *negatively* (ρ = −0.44): on average it scored vacancy 5, the humans' least preferred, among the most similar. Requirement-level SBERT was indistinguishable from zero. Coverage of the JD's required skills was negatively associated with human preference (ρ = −0.29): the most-preferred vacancy (V1, a .NET role) had the lowest mean required-skill coverage across CVs (0.11) and the least-preferred (V5) the highest (0.48).

**Table 2.** Agreement with the human consensus (29 CVs). ρ: mean within-CV Spearman with 95% bootstrap CI. ρ alt: under the alternative label reading (30 CVs).

| Scorer | Family | ρ (95% CI) | nDCG@3 | Top-1 | ρ alt |
|---|---|---|---|---|---|
| Vacancy prior (LOO, no CV content) | control | 0.55 (0.45, 0.64) | 0.92 | 0.50 | 0.54 |
| TF-IDF cosine | lexical | 0.33 (0.19, 0.47) | 0.87 | 0.50 | 0.38 |
| Equal-weight indicator | combined | 0.24 (0.06, 0.41) | 0.85 | 0.30 | 0.36 |
| SBERT whole-doc, chunked | semantic | 0.21 (0.07, 0.35) | 0.84 | 0.23 | 0.28 |
| Char 3–5-gram TF-IDF | lexical | 0.21 (0.09, 0.33) | 0.87 | 0.47 | 0.28 |
| Expert-weight indicator | combined | 0.19 (0.01, 0.36) | 0.84 | 0.23 | 0.28 |
| BM25 | lexical | 0.16 (0.02, 0.29) | 0.87 | 0.40 | 0.24 |
| Key-term coverage | keyword | 0.04 (−0.09, 0.18) | 0.81 | 0.33 | 0.11 |
| SBERT requirement-level, weighted | semantic | −0.00 (−0.18, 0.18) | 0.80 | 0.33 | −0.04 |
| Skill coverage | keyword | −0.03 (−0.19, 0.12) | 0.79 | 0.33 | −0.08 |
| SBERT requirement-level, mean | semantic | −0.14 (−0.33, 0.05) | 0.77 | 0.27 | −0.09 |
| Required-skill coverage | keyword | −0.29 (−0.45, −0.13) | 0.72 | 0.13 | −0.33 |
| SBERT whole-doc, truncated | semantic | −0.44 (−0.56, −0.29) | 0.69 | 0.13 | −0.40 |

![Fig. 3. Mean within-CV Spearman correlation with the human consensus (95% CI). The dashed line and band show inter-annotator agreement, which compares one annotator with another rather than with the two-annotator consensus and is shown for orientation only.](../results/figures/fig_scorer_agreement.png)

## 6.4 Confirmatory tests

All four confirmatory differences were significant after Holm correction (Table 3). Chunking improved on truncation by 0.65 (H2c). Requirement-level matching beat truncated whole-document matching (H2a), but only because truncation was strongly negative; it was worse than TF-IDF (H2b) and far worse than the vacancy prior (H2d). Every content-based scorer was also below the prior in exploratory comparisons (all bootstrap p < 0.001, unadjusted). The ordering of scorers was essentially unchanged under the alternative reading of the labels (Table 2, last column).

**Table 3.** Confirmatory tests: paired bootstrap over 29 CVs; Δ is the difference in mean within-CV ρ.

| Hypothesis | Comparison | Δ (95% CI) | p | p (Holm) |
|---|---|---|---|---|
| H2a | Requirement-level vs whole-doc truncated | 0.44 (0.23, 0.63) | < 0.001 | 0.002 |
| H2b | Requirement-level vs TF-IDF | −0.33 (−0.58, −0.08) | 0.008 | 0.008 |
| H2c | Whole-doc chunked vs truncated | 0.65 (0.48, 0.81) | < 0.001 | 0.002 |
| H2d | Requirement-level vs vacancy prior | −0.55 (−0.78, −0.32) | < 0.001 | 0.002 |

## 6.5 Supervised models and leakage (RQ4)

Under the pre-specified doubly held-out scheme, no model exceeded chance (Table 4): the best logistic model (M1) reached ρ = 0.03 and AUC = 0.52, and the full model M4 was below chance (ρ = −0.26, 95% CI −0.40 to −0.10; AUC = 0.41). Random forests were worse throughout. The same M4 logistic model looked useful when the vacancy was allowed into training: ρ = 0.33 under a random pair split and 0.34 under a CV-grouped split (Table 5). In this crossed dataset, grouping by CV alone did not remove the optimism because test vacancies remained represented in training. This illustrates why both dimensions should be considered when evaluating generalisation; it is evidence from this dataset, not proof that every CV-grouped evaluation is invalid.

**Table 4.** Supervised models, doubly held out (target: consensus top two of five; all 30 CVs / 150 pairs; CV 5 has five non-top-two labels).

| Features | LR ρ (95% CI) | LR AUC | RF ρ | RF AUC |
|---|---|---|---|---|
| M0 keyword | −0.00 (−0.16, 0.15) | 0.52 | −0.15 | 0.46 |
| M1 + TF-IDF | 0.03 (−0.15, 0.20) | 0.52 | −0.18 | 0.49 |
| M2 + whole-doc SBERT | −0.02 (−0.18, 0.15) | 0.48 | −0.25 | 0.43 |
| M3 + requirement-level SBERT | −0.08 (−0.23, 0.09) | 0.48 | −0.33 | 0.39 |
| M4 full | −0.26 (−0.40, −0.10) | 0.41 | −0.30 | 0.39 |

**Table 5.** The same model (M4, logistic) under three split schemes (exploratory).

| Split | Vacancy seen in training? | CV seen in training? | ρ (95% CI) | AUC |
|---|---|---|---|---|
| Random pairs | yes | yes | 0.33 (0.20, 0.47) | 0.63 |
| CV-grouped | yes | no | 0.34 (0.22, 0.47) | 0.60 |
| Doubly held out | no | no | −0.26 (−0.40, −0.10) | 0.41 |

The SHAP analysis shows how the model exploited vacancy identity (Fig. 4). Its most influential feature was whether the candidate met the stated degree requirement (mean |SHAP| = 0.90 log-odds), but only vacancies 1 and 2 state a degree — the two vacancies the annotators preferred — so this feature and its missing-value indicator effectively identify the vacancy. The model also gave opposite-signed coefficients to two strongly related similarity features (mean requirement similarity −0.87, mean similarity over required items +0.89), a symptom of collinearity. Importance rankings were moderately stable across folds (mean pairwise Spearman 0.74). Following the deployment rule, the model is kept as a research artefact and not used by the tool.

![Fig. 4. Global feature importance of the M4 logistic model (mean |SHAP|, log-odds).](../results/figures/fig_shap_global.png)

## 6.6 Is there any resume-specific signal? (post hoc)

Because every scorer fell below the vacancy prior, we added a post-hoc analysis after seeing the results (decision log D4): each score was centred on its vacancy mean, human relevance was centred on its leave-one-out vacancy mean, and within-CV correlation was recomputed. After this adjustment, most scorer estimates were close to zero and their confidence intervals included zero. Key-term coverage was negatively associated (ρ = −0.19, CI −0.36 to −0.01); chunked SBERT (0.08, −0.09 to 0.24), character n-grams (0.03, −0.13 to 0.21) and requirement-level SBERT (0.01, −0.15 to 0.17) were close to zero, while TF-IDF's raw advantage disappeared (−0.15, −0.30 to 0.01). The two annotators' vacancy-adjusted agreement was also close to zero (ρ = −0.03, −0.21 to 0.16). This exploratory analysis found no clear evidence of consistent resume-specific agreement, but its confidence intervals remain compatible with small positive and negative associations. Given the limited sample and post-hoc design, these results are inconclusive; they do not establish that resume-specific fit cannot be measured.

In exploratory GEE logistic regressions of the top-two label clustered by CV [16], truncated SBERT similarity was negatively associated with human preference (odds ratio per SD 0.63, 95% CI 0.45–0.89, p = 0.008); associations for skill coverage, TF-IDF, character n-grams and requirement-level similarity were not significant. These models treat vacancies as fixed and are reported for completeness.

## 6.7 Pending studies

**Extraction accuracy (RQ1).** Micro and macro precision, recall and F1 for skills, mean absolute error for years of experience, and accuracy for degree level on a double-annotated gold set: [RESULT TO BE INSERTED AFTER EXPERIMENT].

**Threshold calibration and gap flags (RQ5).** Calibrated requirement-level thresholds and precision/recall of the tool's weak-match flags against annotators' Met/Partial/Unmet judgements: [RESULT TO BE INSERTED AFTER EXPERIMENT].

**Third-party benchmark.** Document-reuse audit and JD-grouped results on the cnamuangtoun resume–JD fit dataset (labels of undocumented provenance; secondary evidence only): [RESULT TO BE INSERTED AFTER EXPERIMENT].

**Usability.** System Usability Scale [24] and task success for 10–15 participants: [RESULT TO BE INSERTED AFTER EXPERIMENT].

# 7. Discussion

**What the numbers say.** On this human-ranked resume–vacancy dataset, the leave-one-CV-out vacancy prior agreed with human rankings more than any content-based scorer. This prior is a diagnostic control, not a deployable matcher: it uses other CVs' human rankings to estimate stable vacancy preference. Its result warns that, on a small fixed set of JDs, a method can appear effective by favouring generally preferred vacancies — for example because a JD is long and shares more vocabulary with every resume, as TF-IDF did here — without demonstrating added resume-specific value. We did not re-implement the method of Vanetik and Kogan [2], so we cannot say how much of the agreement they report reflects vacancy-level effects, but our analysis suggests that the question is worth asking of results on these data.

**Truncation is not a detail.** Silent truncation changed the sign of the semantic score's agreement. With 92% of CVs and every vacancy beyond the 256-token limit, the truncated embedding compared the opening of each document — for vacancies, often company description — rather than its substance. Chunking, a one-line change, restored positive agreement. Systems that embed whole resumes with this class of model, including the reference design [1], should chunk or match at a finer granularity and should report which they do.

**Requirement-level matching: not supported here, not yet tested fairly.** Our main hypothesis was not supported. Two explanations are plausible and not mutually exclusive. The JD parser, which relies on line-level section headers, failed on these single-line vacancies and used only a minority of their sentences. And with five similar developer vacancies, maximum-similarity aggregation saturates: every developer CV contains some sentence close to "experience with REST APIs". We did not tune the parser on these 30 CVs, because doing so after seeing the results would overfit the test set. The segmentation fix is pre-registered for the next study.

**Grouping by one dimension is not enough.** In this crossed dataset, CV-grouped validation reported ρ = 0.34 for a model whose performance under doubly held-out validation was −0.26. The test vacancies remained represented in training under the CV-grouped split. The SHAP analysis was consistent with the model relying on vacancy identity, including through the degree-requirement feature and its missing-value indicator. This is a concrete illustration of a leakage risk in crossed CV–vacancy data, rather than proof that every CV-grouped evaluation is invalid.

**Implications for tool design.** An indicator scored by the tool itself can be gamed (listing two tools raised a component by 23 points) and, on current evidence, should not be presented as a measure of hiring prospects. We therefore present evidence first — which requirement, which resume line — keep thresholds visibly provisional until calibrated, and constrain advice to describing genuine experience.

# 8. Limitations

The human-ranked data are small (30 CVs, 150 pairs) and cover five vacancies from one occupation, so results are conditional on those vacancies and do not establish generalisation to other roles. The vacancy prior is a diagnostic benchmark constructed from other CVs' human rankings, not a method available at deployment time. The post-hoc vacancy-adjusted analysis is exploratory and its near-zero estimates should not be read as proof that resume-specific fit is absent. Inter-annotator agreement was low, which limits the attainable agreement for any system and reduces power; the annotators had computer-science rather than HR backgrounds [2]. The label-array format is ambiguous; we followed the reading implied by the authors' averaging and showed that conclusions hold under the alternative. Presentation order was not recorded. Our GEE models cluster by CV only. The skill taxonomy is a hand-curated seed rather than ESCO or O*NET, and extraction accuracy has not yet been measured (RQ1). Requirement-level matching was evaluated with a JD parser that failed on the vacancies' format, so its negative result applies to the pipeline as implemented rather than to the idea in general. The encoder is a small general-purpose model; larger or domain-adapted encoders may behave differently. Finally, human relevance rankings are not hiring outcomes, and nothing here licenses claims about shortlisting probability.

# 9. Ethical Considerations

Resume screening affects people's livelihoods, and automated scores can encode and scale bias [15]. The pipeline masks direct identifiers before storage or embedding, excludes protected and proxy attributes from features by construction, and processes uploaded resumes in memory only. It is framed as decision support for job seekers, not as a screening tool for employers, and its indicator is labelled as compatibility with a given JD, not a probability of success. Recommendations never suggest adding skills the candidate lacks, and the tool warns when newly listed skills lack supporting evidence. The Study 1 data are published, anonymised CVs used under their GPL-3.0 licence and cited as required; the dataset is downloaded at run time rather than redistributed. The planned annotation and user studies will seek institutional ethics approval and informed consent, and will not collect demographic data beyond what the analyses require.

# 10. Conclusion and Future Work

We built an explainable resume–JD compatibility pipeline and evaluated it against human rankings with controls for the confounds that make such evaluations optimistic. The picture that emerged is sobering: the diagnostic vacancy prior agreed with human rankings more than the content-based scorers; truncation reversed semantic agreement; requirement-level matching did not outperform TF-IDF as implemented; and a supervised model that looked useful under CV-grouped validation performed below chance under doubly held-out validation. The exploratory vacancy-adjusted analysis found no clear evidence of consistent resume-specific agreement, but is inconclusive rather than proof that such signal cannot be measured. These findings identify useful evaluation checks — a vacancy-preference control, a truncation check and doubly held-out validation — for future claims about semantic resume matching.

The system contribution follows the same logic as the evaluation: because we could not demonstrate that an automatic score ranks candidates as people do, the tool is built to show evidence and measure the user's own writing rather than to assert a verdict or write the CV for them.

Next steps are (1) a larger annotation study on diverse roles drawn from the Djinni corpus [23], using pooled candidate selection and blinded, double-annotated relevance judgements, with a pre-registered, header-independent JD segmenter; (2) the extraction gold set and threshold calibration (RQ1, RQ5); (3) the third-party benchmark with a reuse audit; and (4) a usability study of the evidence-first report.

# References

[1] N. Hussin, M. H. Suparman, and M. A. A. Rushdan, "An intelligent NLP-based system for resume screening and ATS-optimised resume generation," *Int. J. Perceptive and Cognitive Computing*, vol. 12, no. 2, pp. 129–134, 2026, doi: 10.31436/ijpcc.v12i2.719.

[2] N. Vanetik and G. Kogan, "Job vacancy ranking with sentence embeddings, keywords, and named entities," *Information*, vol. 14, no. 8, Art. no. 468, 2023, doi: 10.3390/info14080468.

[3] C. Qin, H. Zhu, T. Xu, C. Zhu, and L. Jiang, "Enhancing person-job fit for talent recruitment: An ability-aware neural network approach," in *Proc. 41st Int. ACM SIGIR Conf.*, 2018, pp. 25–34.

[4] C. Zhu, H. Zhu, H. Xiong, C. Ma, F. Xie, P. Ding, and P. Li, "Person-job fit: Adapting the right talent for the right job with joint representation learning," *ACM Trans. Manage. Inf. Syst.*, vol. 9, no. 3, Art. no. 12, 2018, doi: 10.1145/3234465.

[5] J. Martinez-Gil, A. Paoletti, and M. Pichler, "A novel approach for learning how to automatically match job offers and candidate profiles," *Inf. Syst. Front.*, vol. 22, pp. 1265–1274, 2020, doi: 10.1007/s10796-019-09929-7.

[6] G. Salton and C. Buckley, "Term-weighting approaches in automatic text retrieval," *Inf. Process. Manage.*, vol. 24, no. 5, pp. 513–523, 1988.

[7] S. E. Robertson, S. Walker, S. Jones, M. Hancock-Beaulieu, and M. Gatford, "Okapi at TREC-3," in *Proc. 3rd Text REtrieval Conf. (TREC-3)*, NIST Special Publication 500-225, 1995, pp. 109–126.

[8] N. Reimers and I. Gurevych, "Sentence-BERT: Sentence embeddings using Siamese BERT-networks," in *Proc. EMNLP-IJCNLP*, 2019, pp. 3982–3992.

[9] W. Wang, F. Wei, L. Dong, H. Bao, N. Yang, and M. Zhou, "MiniLM: Deep self-attention distillation for task-agnostic compression of pre-trained transformers," in *Adv. Neural Inf. Process. Syst. (NeurIPS)*, vol. 33, 2020.

[10] Sentence-Transformers, "all-MiniLM-L6-v2 model card," Hugging Face. [Online]. Available: https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2

[11] S. Kaufman, S. Rosset, C. Perlich, and O. Stitelman, "Leakage in data mining: Formulation, detection, and avoidance," *ACM Trans. Knowl. Discov. Data*, vol. 6, no. 4, Art. no. 15, 2012.

[12] S. Kapoor and A. Narayanan, "Leakage and the reproducibility crisis in machine-learning-based science," *Patterns*, vol. 4, no. 9, Art. no. 100804, 2023.

[13] S. M. Lundberg and S.-I. Lee, "A unified approach to interpreting model predictions," in *Adv. Neural Inf. Process. Syst. (NeurIPS)*, vol. 30, 2017, pp. 4765–4774.

[14] S. M. Lundberg *et al.*, "From local explanations to global understanding with explainable AI for trees," *Nat. Mach. Intell.*, vol. 2, no. 1, pp. 56–67, 2020.

[15] M. Raghavan, S. Barocas, J. Kleinberg, and K. Levy, "Mitigating bias in algorithmic hiring: Evaluating claims and practices," in *Proc. ACM Conf. Fairness, Accountability, and Transparency (FAT\*)*, 2020, pp. 469–481.

[16] K.-Y. Liang and S. L. Zeger, "Longitudinal data analysis using generalized linear models," *Biometrika*, vol. 73, no. 1, pp. 13–22, 1986.

[17] B. Efron and R. J. Tibshirani, *An Introduction to the Bootstrap*. New York, NY, USA: Chapman & Hall, 1993.

[18] S. Holm, "A simple sequentially rejective multiple test procedure," *Scand. J. Statist.*, vol. 6, no. 2, pp. 65–70, 1979.

[19] K. Järvelin and J. Kekäläinen, "Cumulated gain-based evaluation of IR techniques," *ACM Trans. Inf. Syst.*, vol. 20, no. 4, pp. 422–446, 2002.

[20] F. Pedregosa *et al.*, "Scikit-learn: Machine learning in Python," *J. Mach. Learn. Res.*, vol. 12, pp. 2825–2830, 2011.

[21] S. Seabold and J. Perktold, "Statsmodels: Econometric and statistical modeling with Python," in *Proc. 9th Python in Science Conf.*, 2010, pp. 92–96.

[22] L. Breiman, "Random forests," *Mach. Learn.*, vol. 45, no. 1, pp. 5–32, 2001.

[23] N. Drushchak and M. Romanyshyn, "Introducing the Djinni recruitment dataset: A corpus of anonymized CVs and job postings," in *Proc. 3rd Ukrainian Natural Language Processing Workshop (UNLP) @ LREC-COLING 2024*, Torino, Italy, 2024, pp. 8–13.

[24] J. Brooke, "SUS: A 'quick and dirty' usability scale," in *Usability Evaluation in Industry*, P. W. Jordan *et al.*, Eds. London, U.K.: Taylor & Francis, 1996, pp. 189–194.

[25] Sentence-Transformers, "Quickstart," documentation. [Online]. Available: https://www.sbert.net/docs/quickstart.html

[26] A. Bhola, K. Halder, A. Prasad, and M.-Y. Kan, "Retrieving skills from job descriptions: A language model based extreme multi-label classification framework," in *Proc. 28th Int. Conf. Computational Linguistics (COLING)*, 2020, pp. 5832–5842, doi: 10.18653/v1/2020.coling-main.513.

[27] M. Zhang, K. N. Jensen, S. D. Sonniks, and B. Plank, "SkillSpan: Hard and soft skill extraction from English job postings," in *Proc. NAACL-HLT*, 2022, pp. 4962–4984, doi: 10.18653/v1/2022.naacl-main.366.

[28] N. Muennighoff, N. Tazi, L. Magne, and N. Reimers, "MTEB: Massive text embedding benchmark," in *Proc. 17th Conf. European Chapter of the ACL (EACL)*, 2023, pp. 2014–2037, doi: 10.18653/v1/2023.eacl-main.148.

[29] R. Artstein and M. Poesio, "Survey article: Inter-coder agreement for computational linguistics," *Computational Linguistics*, vol. 34, no. 4, pp. 555–596, 2008, doi: 10.1162/coli.07-034-R2.

# Appendix A. Reproducibility checklist

| Item | Location |
|---|---|
| Frozen analysis plan (dated) | `paper/00_research_design.md` |
| Deviations and post-hoc analyses | `paper/decision_log.md` (D3–D5) |
| Data download and preparation | `scripts/prepare_vanetik.py` |
| Encoder download and verification | `scripts/fetch_minilm.py`, `tests/test_minilm_reference.py` |
| Confirmatory and exploratory analyses | `scripts/run_study1.py`, `scripts/run_study1_posthoc.py` |
| All tables and figures | `results/tables/`, `results/figures/` |
| Summary metrics and environment | `results/metrics/study1_summary.json` |
