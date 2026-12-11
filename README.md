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

The repository is organised by responsibility so that the research, application, experiments and supporting material are easy to find.

```text
resume-jd-compatibility/
│
├── README.md                    # Project overview and navigation
├── LICENSE                      # Project licence
├── requirements.txt             # Python dependencies
├── requirements-lock.txt        # Pinned dependency versions
├── Dockerfile                   # Container configuration
├── render.yaml                  # Deployment configuration
├── .gitignore                   # Files excluded from version control
│
├── paper/                       # Research design and manuscript
│   ├── 00_research_design.md
│   ├── paper_draft.md
│   ├── paper_draft.docx
│   ├── decision_log.md
│   └── annotation_guidelines.md
│
├── docs/                        # Product, model and design documentation
│   ├── PRODUCT_DOCUMENTATION.md
│   ├── MODEL_AND_TRAINING.md
│   ├── UX_AUDIT.md
│   ├── DESIGN_DIRECTION.md
│   └── archive/
│
├── src/                         # Core research and matching logic
│   ├── parsing and preprocessing
│   ├── skill extraction and normalization
│   ├── lexical and semantic matching
│   ├── evaluation and explainability
│   └── recommendations and reporting
│
├── app/                         # Streamlit application
│   ├── app.py
│   ├── views.py
│   ├── components.py
│   └── tokens.py
│
├── scripts/                     # Reproducible study and data workflows
│   ├── run_study1.py
│   ├── run_experiments.py
│   ├── audit_dataset.py
│   └── supporting preparation scripts
│
├── notebooks/                   # Exploratory and study notebooks
│
├── results/                     # Generated and reported study outputs
│   ├── figures/
│   ├── metrics/
│   └── tables/
│
├── data/                        # Data assets and controlled data locations
│   └── skills/
│
├── models/                      # Model artefact location (weights not committed)
│
└── tests/                       # Automated tests and test fixtures
    ├── fixtures/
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

- [x] Research design and decision log
- [x] Core parsing, extraction and matching modules
- [x] Streamlit application structure
- [x] Study 1 analysis artefacts
- [x] Research manuscript draft
- [x] Automated test suite authored
- [ ] Re-run all experiments from a clean environment
- [ ] Verify end-to-end setup and deployment
- [ ] Complete further studies and independent validation

The checked-in outputs are the reported artefacts; a clean, end-to-end reproduction should be completed before claiming full reproducibility.

## Responsible use and limitations

This tool is intended for research and decision support. A compatibility score is not a measure of a person's potential, employability or overall merit. It can reflect omissions in a resume, limitations in the job description, taxonomy coverage and model assumptions. It should not be used as the sole basis for screening or rejecting candidates.

Do not commit personal resumes, identifiable applicant information, private annotations, API keys, deployment secrets or third-party datasets unless their use and redistribution are explicitly permitted.

## Acknowledgements and contributions

This is an academic research project developed in a group setting. Contributions, authorship and institutional details should be read from the research manuscript. The repository should not imply sole authorship of collaborative work.

---

<div align="center">

**Built to question the score, not just calculate it.**

</div>
