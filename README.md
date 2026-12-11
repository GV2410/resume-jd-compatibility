<div align="center">

# Resume–JD Compatibility

### Evidence-first resume analysis, backed by a leakage-aware research study

**Can a resume–job description score be trusted—and what evidence is it actually using?**

[![Tests](https://github.com/GV2410/resume-jd-compatibility/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/GV2410/resume-jd-compatibility/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![Status](https://img.shields.io/badge/Status-Research%20prototype-2C5364)

[**Read the case study**](docs/CASE_STUDY.md) · [Research design](paper/00_research_design.md) · [Model evaluation](docs/MODEL_AND_TRAINING.md) · [Product documentation](docs/PRODUCT_DOCUMENTATION.md)

</div>

---

## The idea

Most resume–job description tools return a match score and ask users to trust it. This project takes a different approach: **show which requirement is supported by which line of the resume, explain the evidence, and make limitations visible.**

It combines a research evaluation with a Streamlit workbench for job seekers. The system parses a resume and a job description, separates required from preferred criteria, surfaces evidence and gaps, and lets a candidate test truthful edits without generating claims on their behalf.

> **Not an ATS simulator. Not a hiring predictor.** It is a research prototype for evidence-led resume analysis and candidate decision support.

## The research in one view

Study 1 re-analysed public human rankings for **30 CVs × 5 software-developer vacancies** (150 pairs), with two annotators. Twelve unsupervised scorers and a supervised relevance model were evaluated with attention to the crossed CV–vacancy structure.

| What we tested | What the evidence showed |
|---|---|
| Vacancy preference vs resume content | A diagnostic vacancy-only prior reached mean within-CV Spearman ρ = **0.55** (95% CI 0.45–0.64); the best content-based scorer, TF-IDF, reached **0.33** (0.19–0.47). |
| Long-document semantic matching | 92.3% of CVs and all vacancies exceeded MiniLM's 256-token limit. Truncated whole-document SBERT reached **−0.44**; chunking improved it to **0.21**. |
| Supervised model generalisation | M4 logistic regression AUC fell from **0.63** under random pairs to **0.41** when both CV and vacancy were held out. The model is not deployed. |
| Human reference quality | Annotator agreement was modest: mean within-CV Spearman ρ = **0.18** (95% CI 0.01–0.37). |

These results are conditional on a small set of five vacancies. They do not establish general performance across occupations or labour markets. The detailed analysis, confidence intervals, and limitations are in the [case study](docs/CASE_STUDY.md) and [manuscript](paper/paper_draft.md).

### Selected research visuals

**Scorer agreement with human rankings**

![Scorer correlation results](results/figures/fig_scorer_correlation.png)

**Why truncation matters**

![Document token-length diagnostics](results/figures/fig_token_lengths.png)

**Supervised model evaluation**

![Supervised ROC and precision-recall curves](results/figures/fig_supervised_roc_pr.png)

## What the application does

| Workspace | What a candidate can do |
|---|---|
| **Setup** | Upload a PDF/DOCX resume and provide a job description; review extracted text and parsing warnings |
| **Overview** | Inspect an overall component indicator, strongest evidence, and priority gaps |
| **Requirements** | See each job requirement alongside the strongest supporting resume sentence |
| **Skills** | Review skills as *Evidenced*, *Named only*, or *Absent* |
| **Workbench** | Test a drafted resume line against requirements and see what it adds |
| **Compare ads** | Compare how one resume's evidence aligns with analysed postings |
| **Report** | Export the analysis as a PDF |

### The distinctive feature: a truthful line workbench

Instead of generating replacement bullet points, the workbench measures a candidate's own draft:

- **Leverage:** how many requirements a resume line is the strongest evidence for.
- **Dead weight:** lines that support no requirement for the selected posting.
- **Draft impact:** whether a proposed line improves evidence for a requirement.
- **Truthfulness warning:** flags a draft that introduces a skill not otherwise evidenced in the resume.

## How it works

~~~mermaid
flowchart LR
    A[Resume PDF/DOCX] --> B[Extract, mask PII, detect sections]
    C[Job description] --> D[Parse and classify requirements]
    B --> E[Resume profile and skill evidence]
    D --> F[Required and preferred criteria]
    E --> G[Lexical + semantic features]
    F --> G
    G --> H[Requirement-to-sentence matching]
    H --> I[Indicator, evidence, gaps]
    I --> J[Truthful edit workbench]
    J --> K[PDF report]
~~~

The shared pipeline powers both the interface and research workflow. Resume text is processed in the application server process; CV text is not sent to a third-party service for analysis. The semantic encoder is the pretrained all-MiniLM-L6-v2 model, used without fine-tuning. The supervised model trained for Study 1 is deliberately excluded from the product because it failed the doubly held-out evaluation.

## Technology

- **Application:** Python, Streamlit
- **Document processing:** pdfplumber, python-docx
- **Matching:** TF-IDF / lexical features, all-MiniLM-L6-v2, ONNX Runtime
- **Modelling & evaluation:** scikit-learn, statsmodels, SHAP
- **Reporting & quality:** Matplotlib, ReportLab, pytest
- **Deployment configuration:** Docker, Render

## Run locally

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

Run tests:

~~~bash
python -m pytest -q
~~~

Reproduce Study 1:

~~~bash
python scripts/prepare_vanetik.py
python scripts/run_study1.py
python scripts/run_study1_posthoc.py
~~~

## Limitations and current status

- Study 1 uses 30 annotated CVs and five vacancies; conclusions are conditional on this dataset.
- Human agreement is weak, so the reference rankings are noisy.
- Skill extraction still needs a gold-standard precision/recall evaluation.
- Requirement-strength thresholds (0.45 / 0.60) are provisional.
- The planned usability study and broader benchmark validation are pending.
- The supervised model is not deployed; the product uses a transparent component indicator.

The project is a **research prototype with an initial evaluation**, not a validated employment-screening system. A compatibility indicator is not a measure of a person's potential, employability, or overall merit.

---

<div align="center">

[**Full case study →**](docs/CASE_STUDY.md)

*Built to question the score, not just calculate it.*

</div>
