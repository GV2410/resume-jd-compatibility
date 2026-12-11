# Case study: Resume–JD Compatibility

> **Research question:** When a resume is compared with a job description, do semantic matching systems provide a more trustworthy signal than simpler keyword-based approaches?

This project combines a research evaluation with a candidate-facing analysis workbench. Its central design principle is **show the evidence behind a match, not just a score**.

- [Project README](../README.md)
- [Research design](../paper/00_research_design.md)
- [Study 1 manuscript](../paper/paper_draft.md)
- [Model and training notes](MODEL_AND_TRAINING.md)
- [Product documentation](PRODUCT_DOCUMENTATION.md)
- [Research results and figures](../results/README.md)

---

## 1. The problem

Resume–job description tools often compress a complicated judgement into a single compatibility or “ATS” score. That number can look objective even when it is driven by document length, repeated vacancy wording, missing information, or validation leakage.

The project investigates two connected problems:

1. **Measurement:** Do lexical and semantic matching methods agree with human rankings when the evaluation controls for the fact that the same resumes and vacancies appear in multiple pairs?
2. **Usefulness:** Can a job seeker inspect the evidence for each requirement and make truthful, targeted edits without having the tool invent resume claims?

The work does **not** aim to predict hiring outcomes, reverse-engineer proprietary applicant tracking systems, or rank people for employers.

## 2. Study 1: what was evaluated

The initial evaluation re-analyses a public human-ranked dataset from Vanetik & Kogan (2023).

| Dataset element | Study 1 |
|---|---:|
| Public dataset | 65 anonymised developer CVs and 5 US software-developer vacancies |
| CVs with human rankings used in this study | 30 |
| Vacancy–CV pairs | 150 |
| Human annotators | 2 |
| Unsupervised scoring approaches compared | 12 |
| Primary ranking measure | Mean within-CV Spearman correlation |
| Confidence intervals | CV-level bootstrap, 2,000 resamples |

The primary comparison is calculated **within each CV** across the five vacancies. One CV has a constant consensus ranking, so the scorer-agreement correlations use 29 CVs. Results are conditional on these five vacancies; the study does not claim generalisation to other roles or labour markets.

### Evaluation design

The analysis compares keyword coverage, TF-IDF, BM25, character n-gram similarity, whole-document Sentence-BERT (truncated and chunked), requirement-level Sentence-BERT, and combined indicators.

A leave-one-out **vacancy prior** is included as a diagnostic control. It uses the other CVs' average human ranking for each vacancy and does not use the current CV's content. It is not a candidate-matching method. It tests whether a scorer is learning resume-specific fit rather than simply favouring a generally preferred vacancy.

The supervised relevance model is also tested under three validation schemes:

- Random pair split
- CV-grouped split
- Doubly held-out split, withholding both the test CV and the test vacancy

The doubly held-out split is the key generalisation check because the data are crossed: every CV is paired with multiple vacancies, and every vacancy appears with multiple CVs.

## 3. What the evidence showed

### Finding A — a vacancy-only baseline beat the content-based scorers

The diagnostic vacancy prior reached mean within-CV Spearman **ρ = 0.55** (95% CI 0.45–0.64). The strongest content-based scorer in this comparison, TF-IDF cosine, reached **ρ = 0.33** (95% CI 0.19–0.47).

This does not make the vacancy prior a useful product. It demonstrates that, in this small dataset, general vacancy preference was a stronger signal than the resume-specific content signal measured by the tested scorers.

### Finding B — encoder truncation materially changed the result

The all-MiniLM-L6-v2 encoder accepts up to 256 word pieces per input. In this dataset, **92.3% of CVs** and **all five vacancies** exceeded that length.

| Whole-document method | Mean within-CV Spearman |
|---|---:|
| SBERT, truncated | **−0.44** |
| SBERT, chunked | **0.21** |

Chunking restored positive agreement relative to truncating the documents (Δρ = 0.65; Holm-adjusted p = 0.002). That improvement is useful engineering evidence, but the chunked score still did not outperform the vacancy-prior diagnostic.

### Finding C — requirement-level semantic similarity did not beat TF-IDF here

The weighted requirement-level Sentence-BERT scorer had mean within-CV Spearman approximately **0.00**. The pre-specified comparison did not support the claim that this implementation outperformed TF-IDF (Δρ = −0.33; p = 0.008).

The product nevertheless uses requirement-to-sentence evidence matching for transparency and to avoid relying on one truncated whole-document representation. This is a product-design choice, **not a claim that Study 1 established its predictive superiority**.

### Finding D — the supervised model failed the stronger holdout test

The M4 logistic model appeared promising when the same vacancies could appear in training and test data. Its performance fell below chance when the test vacancy was also withheld.

| Validation scheme | Mean within-CV ρ | Top-two AUC |
|---|---:|---:|
| Random pairs | 0.33 | 0.63 |
| CV grouped | 0.34 | 0.60 |
| **CV + vacancy doubly held out** | **−0.26** | **0.41** |

The supervised model is therefore **not deployed**. The code checks a validation flag before loading a trained model; the product uses a transparent component indicator instead.

### Finding E — human labels were themselves noisy

Mean within-CV agreement between the two annotators was **ρ = 0.18** (95% CI 0.01–0.37). That is a weak reference signal. It limits what can be concluded about which matching method is best and makes better annotation a priority for future studies.

## 4. The candidate-facing workbench

The application turns the analysis into an inspectable workflow:

1. **Prepare the inputs.** Upload a PDF/DOCX resume and provide a job description. The application extracts text, masks contact details, identifies resume sections, and flags parsing uncertainty for correction.
2. **Understand the posting.** Requirements are separated from responsibilities and other posting text. Required and preferred requirements remain distinct.
3. **Inspect the evidence.** Each requirement is compared with resume sentences; the report shows the strongest supporting line and a provisional match-strength indicator.
4. **Review skills and experience.** Skills are classified as *Evidenced*, *Named only*, or *Absent*. Experience and education components are assessed only where the posting states relevant criteria.
5. **Improve the resume without inventing claims.** The line workbench shows which requirements a line supports, identifies low-leverage lines, and lets the candidate test a draft. A draft that introduces a skill not evidenced elsewhere triggers a warning.
6. **Keep a report.** The analysis can be exported as a PDF.

The skill matcher uses a curated taxonomy of **175 canonical skills and aliases**. Requirement-similarity thresholds (0.45 and 0.60) remain provisional pending a gold-standard annotation study.

## 5. System flow

~~~mermaid
flowchart TD
    A[Resume PDF or DOCX] --> B[Text extraction]
    B --> C[PII masking and section detection]
    D[Job description] --> E[Requirement and responsibility parsing]
    C --> F[Resume profile and skill evidence]
    E --> G[Required and preferred requirements]
    F --> H[Lexical and semantic feature pipeline]
    G --> H
    H --> I[Requirement-to-sentence evidence matching]
    I --> J[Transparent component indicator]
    J --> K[Evidence report and skill gaps]
    K --> L[Truthful edit workbench]
    L --> M[PDF report]
~~~

The Streamlit interface calls the shared analysis pipeline; it does not implement a second scoring path. CV text is processed in the application server process and is not sent to a third-party service for analysis.

## 6. Responsible-use decisions

| Risk | Design response |
|---|---|
| False confidence from one score | Components and the supporting resume evidence are visible |
| Keyword stuffing | Skills distinguish evidenced from named-only |
| Invented experience | Recommendations ask users to describe real experience or treat gaps as learning goals |
| Protected-attribute leakage | Feature engineering rejects protected-attribute feature names |
| Unvalidated model | A deployment gate prevents the supervised model from being loaded |
| Sensitive resume text | Contact details are masked before analysis; CVs remain in memory |

This is a **job-seeker decision-support prototype**, not an employment screening system. A match indicator is not a measure of someone's potential, employability, or overall merit.

## 7. Reproduce the project

Use Python 3.11+ (the checked-in lockfile records the tested dependency versions).

~~~bash
git clone https://github.com/GV2410/resume-jd-compatibility.git
cd resume-jd-compatibility

python -m venv .venv
# Windows
.venv\\Scripts\\activate
# macOS / Linux
source .venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt

python scripts/fetch_minilm.py
streamlit run app/app.py
~~~

Run the automated test suite:

~~~bash
python -m pytest -q
~~~

To reproduce Study 1 outputs:

~~~bash
python scripts/prepare_vanetik.py
python scripts/run_study1.py
python scripts/run_study1_posthoc.py
~~~

The source dataset is downloaded by the preparation script and is not redistributed in this repository. Follow the source dataset's licence and terms.

## 8. What remains open

- Build a double-annotated gold set for skill, experience, education, and requirement-evidence extraction.
- Calibrate requirement-level match-strength thresholds against human judgement.
- Complete the third-party benchmark audit and independent validation.
- Run the planned usability study for gap flags, evidence explanations, and the editing workbench.
- Complete privacy notice and terms before public deployment.

The current manuscript reports Study 1 only. The extraction gold-set study and usability study are pending. The product should continue to be described as a **research prototype with an initial evaluation**, not a validated hiring or ranking model.

---

*The project's most important outcome is not a high score. It is the decision not to ship a model after a stronger validation design exposed that it did not generalise.*
