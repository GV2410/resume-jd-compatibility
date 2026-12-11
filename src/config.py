"""Central configuration for the resume–JD compatibility project.

Every value that could influence a research result lives here so that it is
recorded in one place and can be reported in the paper's Experimental Setup.

Values marked PROVISIONAL are placeholders chosen before any data was seen.
They must be calibrated (Phase 9) on the requirement-level annotations and the
calibrated values written back here, with the change noted in
paper/decision_log.md.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
INTERIM_DIR = DATA_DIR / "interim"
PROCESSED_DIR = DATA_DIR / "processed"
ANNOTATION_DIR = DATA_DIR / "annotations"
SKILLS_FILE = DATA_DIR / "skills" / "skills_seed.csv"

MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
TABLES_DIR = RESULTS_DIR / "tables"
FIGURES_DIR = RESULTS_DIR / "figures"
METRICS_DIR = RESULTS_DIR / "metrics"

# Sentence-Transformer model. all-MiniLM-L6-v2 truncates input beyond
# 256 word pieces, so whole-document use is evaluated as a baseline only.
SBERT_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
SBERT_CHUNK_WORDS = 150  # words per chunk for chunked whole-document embeddings
# ONNX export of all-MiniLM-L6-v2 (see scripts/fetch_minilm.py and the model card in README).
MINILM_DIR = ROOT / "models" / "minilm"
MINILM_SHA256 = {
    "model.onnx": "6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452",
    "tokenizer.json": "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037",
}

RANDOM_SEED = 42
ALPHA = 0.05
N_BOOTSTRAP = 2000
N_PERMUTATIONS = 5000
N_CV_SPLITS = 5

# PROVISIONAL requirement-level similarity thresholds (cosine).
# Used only for the app's matched/partial/missing display until calibrated.
REQ_MATCH_THRESHOLD = 0.60
REQ_PARTIAL_THRESHOLD = 0.45

# Pre-specified "expert" weights for the weighted requirement similarity.
# Fixed BEFORE seeing data (see paper/00_research_design.md). Do not tune.
EXPERT_REQUIREMENT_WEIGHTS = {"required": 2.0, "preferred": 1.0, "unspecified": 1.0}

# Pre-specified expert component weights for the weighting experiment (H-weighting).
EXPERT_COMPONENT_WEIGHTS = {
    "skill": 0.35,
    "semantic": 0.30,
    "experience": 0.15,
    "education": 0.10,
    "keyword": 0.10,
}

# Attributes that must never become model features (protected or proxies).
PROTECTED_OR_PROXY_TERMS = (
    "name", "gender", "sex", "age", "birth", "dob", "photo", "marital",
    "nationality", "religion", "caste", "ethnic", "race", "address",
    "graduation_year", "university_rank", "location", "employment_gap",
)
