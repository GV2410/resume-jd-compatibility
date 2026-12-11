"""Semantic matching with Sentence-Transformers (pipeline stage: Semantic Matching).

Three granularities are computed so that RQ2/H2 can compare them:

1. whole-document, truncated: the full text is passed to the encoder, which
   silently truncates it (all-MiniLM-L6-v2 keeps the first 256 word pieces).
   This reproduces the common practice and is kept as a baseline.
2. whole-document, chunked: the text is split into ~150-word chunks, each chunk
   is embedded, and the chunk vectors are mean-pooled.
3. requirement-level: each JD requirement is compared with every resume
   sentence; the best-matching sentence is its evidence.

Any object with `encode(list[str]) -> np.ndarray` returning L2-normalised rows
can be used as the encoder, which keeps the module testable without
downloading a model.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from . import config


class Encoder(Protocol):
    name: str
    max_seq_length: int | None

    def encode(self, texts: list[str]) -> np.ndarray: ...


class SbertEncoder:
    """Lazy wrapper around sentence_transformers.SentenceTransformer."""

    def __init__(self, model_name: str = config.SBERT_MODEL_NAME, device: str | None = None):
        from sentence_transformers import SentenceTransformer  # heavy import kept local
        self.model = SentenceTransformer(model_name, device=device)
        self.name = model_name
        self.max_seq_length = getattr(self.model, "max_seq_length", None)
        self._cache: dict[str, np.ndarray] = {}

    def encode(self, texts: list[str]) -> np.ndarray:
        missing = [t for t in dict.fromkeys(texts) if t not in self._cache]
        if missing:
            vecs = self.model.encode(missing, batch_size=64, normalize_embeddings=True,
                                     show_progress_bar=False, convert_to_numpy=True)
            self._cache.update(zip(missing, vecs))
        return np.vstack([self._cache[t] for t in texts]) if texts else np.zeros((0, 384))

    def token_length(self, text: str) -> int:
        """Number of word pieces the model's tokenizer produces (for the truncation audit)."""
        return len(self.model.tokenizer(text, add_special_tokens=True)["input_ids"])


class OnnxMiniLMEncoder:
    """all-MiniLM-L6-v2 run through ONNX Runtime (no PyTorch needed).

    Reproduces sentence-transformers' encoding for this model: WordPiece
    tokenisation truncated at 256 tokens, mean pooling over the attention mask,
    L2 normalisation. Verified to reproduce the similarity matrix published in
    the sentence-transformers quickstart to 4 decimal places
    (tests/test_minilm_reference.py). Files are obtained with
    scripts/fetch_minilm.py, which checks their SHA-256.
    """

    name = config.SBERT_MODEL_NAME
    max_seq_length = 256

    def __init__(self, model_dir=config.MINILM_DIR, batch_size: int = 32):
        import onnxruntime as ort
        from tokenizers import Tokenizer
        model_dir = Path(model_dir)
        self.tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=self.max_seq_length)
        self.tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        self.session = ort.InferenceSession(str(model_dir / "model.onnx"), opts,
                                            providers=["CPUExecutionProvider"])
        self._inputs = {i.name for i in self.session.get_inputs()}
        self.batch_size = batch_size
        self._cache: dict[str, np.ndarray] = {}

    def _encode_batch(self, texts: list[str]) -> np.ndarray:
        enc = self.tokenizer.encode_batch(texts)
        ids = np.array([e.ids for e in enc], dtype=np.int64)
        mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
        feed = {"input_ids": ids, "attention_mask": mask}
        if "token_type_ids" in self._inputs:
            feed["token_type_ids"] = np.zeros_like(ids)
        hidden = self.session.run(None, feed)[0]
        m = mask[..., None].astype(np.float32)
        v = (hidden * m).sum(axis=1) / np.clip(m.sum(axis=1), 1e-9, None)
        return v / np.clip(np.linalg.norm(v, axis=1, keepdims=True), 1e-12, None)

    def encode(self, texts: list[str]) -> np.ndarray:
        missing = [t for t in dict.fromkeys(texts) if t not in self._cache]
        # sort by length so padding inside a batch is minimal
        missing.sort(key=len)
        for i in range(0, len(missing), self.batch_size):
            batch = missing[i:i + self.batch_size]
            self._cache.update(zip(batch, self._encode_batch(batch)))
        return np.vstack([self._cache[t] for t in texts]) if texts else np.zeros((0, 384))

    def token_length(self, text: str) -> int:
        """Untruncated WordPiece length incl. [CLS]/[SEP] (for the truncation audit)."""
        self.tokenizer.no_truncation()
        n = len(self.tokenizer.encode(text).ids)
        self.tokenizer.enable_truncation(max_length=self.max_seq_length)
        return n


class LexicalFallbackEncoder:
    """Character n-gram hashing vectors, L2-normalised.

    NOT a semantic model. Used (a) in unit tests, so the matching code can be
    exercised without downloading a transformer, and (b) by the app to still
    show requirement-to-sentence evidence when SBERT cannot be loaded. Results
    produced with it must never be reported as semantic similarity; the
    pipeline marks them with semantic_mode = "lexical_fallback".
    """

    name = "lexical-fallback (char n-gram hashing)"
    max_seq_length = None

    def __init__(self, n_features: int = 2 ** 13):
        from sklearn.feature_extraction.text import HashingVectorizer
        self.vec = HashingVectorizer(analyzer="char_wb", ngram_range=(3, 5), n_features=n_features,
                                     alternate_sign=False, norm="l2", lowercase=True)

    def encode(self, texts: list[str]) -> np.ndarray:
        return self.vec.transform(texts).toarray() if texts else np.zeros((0, self.vec.n_features))


def chunk_words(text: str, chunk_words: int = config.SBERT_CHUNK_WORDS) -> list[str]:
    """Split text into consecutive chunks of about `chunk_words` words."""
    words = text.split()
    return [" ".join(words[i:i + chunk_words]) for i in range(0, len(words), chunk_words)] or [""]


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.clip(a @ b, -1.0, 1.0))


def whole_document_similarity(resume_text: str, jd_text: str, encoder: Encoder) -> dict[str, float]:
    """Truncated and chunked whole-document cosine similarities.

    Outputs: {"sbert_doc_trunc": float, "sbert_doc_chunked": float}
    Assumptions: chunked vectors are re-normalised after mean pooling.
    """
    trunc = encoder.encode([resume_text, jd_text])
    r_chunks, j_chunks = chunk_words(resume_text), chunk_words(jd_text)
    vecs = encoder.encode(r_chunks + j_chunks)
    r = vecs[: len(r_chunks)].mean(axis=0)
    j = vecs[len(r_chunks):].mean(axis=0)
    r, j = r / (np.linalg.norm(r) or 1.0), j / (np.linalg.norm(j) or 1.0)
    return {"sbert_doc_trunc": _cos(trunc[0], trunc[1]), "sbert_doc_chunked": _cos(r, j)}


@dataclass
class RequirementMatch:
    req_id: int
    requirement: str
    kind: str
    importance: str
    best_sentence: str | None
    similarity: float


def requirement_level_matching(requirements, resume_sentences: list[str],
                               encoder: Encoder) -> tuple[list[RequirementMatch], np.ndarray]:
    """Match every JD requirement to its most similar resume sentence.

    Purpose: the core semantic signal and the evidence shown to users.
    Inputs: list of jd_parser.Requirement; resume sentence units; encoder.
    Outputs: (matches, similarity matrix of shape [n_requirements, n_sentences]).
    Assumptions: max-similarity aggregation — a requirement is as satisfied as
        its best single piece of evidence. Evidence spread across several
        sentences is not combined (a limitation to report).
    """
    if not requirements:
        return [], np.zeros((0, len(resume_sentences)))
    if not resume_sentences:
        return [RequirementMatch(r.req_id, r.text, r.kind, r.importance, None, 0.0)
                for r in requirements], np.zeros((len(requirements), 0))
    req_vecs = encoder.encode([r.text for r in requirements])
    sent_vecs = encoder.encode(resume_sentences)
    sim = np.clip(req_vecs @ sent_vecs.T, -1.0, 1.0)
    best = sim.argmax(axis=1)
    matches = [
        RequirementMatch(r.req_id, r.text, r.kind, r.importance,
                         resume_sentences[best[i]], float(sim[i, best[i]]))
        for i, r in enumerate(requirements)
    ]
    return matches, sim


def aggregate_requirement_similarity(matches: list[RequirementMatch],
                                     weights: dict[str, float] = config.EXPERT_REQUIREMENT_WEIGHTS,
                                     match_threshold: float = config.REQ_MATCH_THRESHOLD) -> dict[str, float]:
    """Summary features of requirement-level similarity.

    Outputs: mean, min, max, weighted mean (pre-specified expert weights),
        mean over required / preferred / responsibility units, and the share
        of requirement units at or above the (provisional) match threshold.
        Missing groups give NaN, which models handle via imputation.
    """
    nan = float("nan")
    if not matches:
        return {k: nan for k in ("req_sim_mean", "req_sim_min", "req_sim_max", "req_sim_weighted",
                                 "req_sim_required_mean", "req_sim_preferred_mean",
                                 "resp_sim_mean", "req_share_above_threshold")}
    sims = np.array([m.similarity for m in matches])
    w = np.array([weights.get(m.importance, 1.0) for m in matches])

    def _mean(sel):
        vals = [m.similarity for m in matches if sel(m)]
        return float(np.mean(vals)) if vals else nan

    reqs = [m for m in matches if m.kind == "requirement"]
    return {
        "req_sim_mean": float(sims.mean()),
        "req_sim_min": float(sims.min()),
        "req_sim_max": float(sims.max()),
        "req_sim_weighted": float((sims * w).sum() / w.sum()),
        "req_sim_required_mean": _mean(lambda m: m.kind == "requirement" and m.importance == "required"),
        "req_sim_preferred_mean": _mean(lambda m: m.kind == "requirement" and m.importance == "preferred"),
        "resp_sim_mean": _mean(lambda m: m.kind == "responsibility"),
        "req_share_above_threshold": (float(np.mean([m.similarity >= match_threshold for m in reqs]))
                                      if reqs else nan),
    }
