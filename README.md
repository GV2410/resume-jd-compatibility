<div align="center">

# Resume–JD Compatibility Research

**An evidence-first study of resume and job-description matching**

[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Research](https://img.shields.io/badge/Focus-Research%20%26%20Evaluation-5B6EAE)](#research-overview)
[![Status](https://img.shields.io/badge/Status-Research%20Project-287D65)](#project-status)

*Can a resume–job description compatibility score be trusted—and does semantic matching actually improve it?*

</div>

---

## Project at a glance

This project studies how accurately automated systems can assess the compatibility between a candidate's resume and a job description. It compares lexical and semantic approaches, examines agreement with human judgements, and investigates how data splitting, vacancy-level information and text truncation can affect evaluation.

The goal is not simply to produce a high matching score. It is to understand what that score represents, where it can fail, and how the result can be communicated transparently.

## Research overview

| Area | What this project covers |
|---|---|
| Problem | Reliability and validity of automated resume–JD matching |
| Methods | Keyword/lexical matching, TF-IDF and semantic similarity |
| Evaluation | Scorer agreement, ranking behaviour and leakage-aware validation |
| Explainability | Skill evidence, match gaps and transparent recommendations |
| Product | A Streamlit workbench for exploring resume–JD compatibility |
| Research output | Study design, analysis, figures, metrics and manuscript |

## Repository structure

The repository is grouped by the role each part plays in the research workflow.

```text
resume-jd-compatibility/
│
├── README.md
├── LICENSE
├── requirements.txt
├── requirements-lock.txt
├── Dockerfile
├── render.yaml
├── .gitignore
├── .dockerignore
│
├── .github/
│   └── workflows/
│       └── tests.yml              # Automated test workflow
│
├── .streamlit/
│   ├── config.toml                # Streamlit configuration
│   └── secrets.toml.example       # Example secrets configuration
│
├── paper/                         # Research and methodology
│   ├── 00_research_design.md
│   ├── annotation_guidelines.md
│   ├── decision_log.md
│   ├── paper_draft.md
│   └── paper_draft.docx
│
├── docs/                          # Product and technical documentation
│   ├── DESIGN_DIRECTION.md
│   ├── MODEL_AND_TRAINING.md
│   ├── PRODUCT_DOCUMENTATION.md
│   ├── UX_AUDIT.md
│   └── archive/
│
├── src/                           # Core implementation
│   ├── parsing and preprocessing
│   ├── skill extraction and normalization
│   ├── matching, evaluation and explainability
│   └── reporting and recommendations
│
├── app/                           # Streamlit application
│   ├── app.py
│   ├── components.py
│   ├── tokens.py
│   └── views.py
│
├── scripts/                       # Data and experiment workflows
│   ├── audit_dataset.py
│   ├── build_annotation_pool.py
│   ├── evaluate_extraction.py
│   ├── fetch_minilm.py
│   ├── prepare_vanetik.py
│   ├── run_experiments.py
│   ├── run_study1.py
│   └── run_study1_posthoc.py
│
├── notebooks/                     # Exploratory and study notebooks
│   ├── 01_data_exploration.ipynb
│   ├── 02_resume_parsing.ipynb
│   ├── 03_skill_extraction.ipynb
│   ├── 04_tfidf_baseline.ipynb
│   ├── 05_sbert_similarity.ipynb
│   ├── 06_statistical_testing.ipynb
│   ├── 07_model_training.ipynb
│   ├── 08_shap_analysis.ipynb
│   └── 09_study1_results.ipynb
│
├── results/                       # Outputs and research evidence
│   ├── figures/
│   ├── metrics/
│   └── tables/
│
├── data/                          # Data workspace and reference assets
│   ├── raw/
│   ├── interim/
│   ├── processed/
│   ├── annotations/
│   └── skills/
│
├── models/                        # Model artefact location
│
└── tests/                         # Quality assurance
    ├── fixtures/
    ├── test_minilm_reference.py
    ├── test_pipeline.py
    ├── test_product.py
    └── test_ui.py
```

## How the work is separated

### 01 — Research and methodology
The `paper/` directory contains the research design, manuscript, annotation guidance and decision log. The `docs/` directory explains the product, model and design decisions.

### 02 — Implementation
The `src/` directory contains reusable Python logic. The `app/` directory contains the Streamlit interface. The `scripts/` directory contains commands used to prepare data, audit inputs and run studies.

### 03 — Experiments and evidence
The `notebooks/` directory contains exploratory analysis. The `results/` directory stores reported figures, tables and metrics. The `data/` directory contains small project-owned reference assets and locations for data that is obtained separately.

### 04 — Quality assurance
The `tests/` directory contains automated checks and sample fixtures. Test results should be reported with the Python version and dependency environment used.

## Getting started

Use Python 3.11 or a compatible version supported by the dependencies.

```bash
git clone https://github.com/GV2410/resume-jd-compatibility.git
cd resume-jd-compatibility

python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt
```

Run the application:

```bash
streamlit run app/app.py
```

Run the tests:

```bash
python -m pytest tests -q
```

Some research datasets and model weights are retrieved through the project's preparation scripts rather than stored in Git. Follow the relevant script instructions and source/licence terms before running a full experiment.

## Research results and interpretation

The repository includes Study 1 summary tables, metrics and figures. Reported results should be interpreted in the context of the study's sampling, annotation and split design. A high score from a random split is not sufficient evidence of generalisation when resumes or vacancies can overlap across folds.

The supervised model is retained as a research artefact; it should not be presented as a production-ready predictor unless subsequent validation supports that claim.

## Project status

**Current stage: Study 1 implemented and analysed; broader validation remains in progress.**

- [x] Research design and decision log
- [x] Core parsing, extraction and matching modules
- [x] Streamlit application structure
- [x] Study 1 analysis artefacts and reported figures
- [x] Study 1 manuscript draft (Markdown is the canonical, current version)
- [x] Automated test suite — latest GitHub Actions run passed
- [ ] Regenerate and verify the Word manuscript against the current Markdown draft
- [ ] Re-run the complete Study 1 workflow from a clean environment and archive the reproduction log
- [ ] Verify end-to-end application setup and deployment in a clean environment
- [ ] Complete Study 2 extraction/requirement annotations and Study 4 usability evaluation
- [ ] Complete the third-party benchmark audit and independent validation

The checked-in Study 1 outputs are the results currently reported in the manuscript. A passing software test suite is not the same as reproducing every experiment. Until the clean reproduction and pending studies are complete, this project should be described as a research prototype with a completed initial evaluation—not as a fully validated or publication-ready system.

**Manuscript note:** paper/paper_draft.md is the source of truth for the current text. The checked-in paper/paper_draft.docx has not yet been regenerated from the latest revisions and should be treated as an older snapshot.

## Responsible use and limitations

This tool is intended for research and decision support. A compatibility score is not a measure of a person's potential, employability or overall merit. It can reflect omissions in a resume, limitations in the job description, taxonomy coverage and model assumptions. It should not be used as the sole basis for screening or rejecting candidates.

Do not commit personal resumes, identifiable applicant information, private annotations, API keys, deployment secrets or third-party datasets unless their use and redistribution are explicitly permitted.

## Acknowledgements and contributions

This is an academic research project developed in a group setting. Contributions, authorship and institutional details should be read from the research manuscript. The repository should not imply sole authorship of collaborative work.

---

<div align="center">

**Built to question the score, not just calculate it.**

*Every score should have evidence behind it. Every recommendation should respect what a person has genuinely done. And every limitation should be visible.*

</div>
