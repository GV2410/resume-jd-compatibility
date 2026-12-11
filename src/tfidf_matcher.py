"""TF-IDF lexical baseline (pipeline stage: Lexical Matching).

Methodological rule: IDF is estimated on a *background corpus* of resumes and
JDs from the training folds only. Fitting a vectorizer on the single
resume–JD pair being scored gives a degenerate IDF (two documents), and fitting
on test documents leaks information.

Known limitations to discuss in the paper: vocabulary dependence, synonyms
("ML" vs "machine learning"), no word order or context, and sensitivity to
phrasing differences.
"""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from .preprocessing import lexical_normalize


class TfidfMatcher:
    """Cosine similarity between TF-IDF vectors of a resume and a JD.

    Attributes:
        vectorizer: fitted sklearn TfidfVectorizer, or None before `fit`.
        mode: "background_idf" after fit, "tf_only" when used without a
            background corpus (the app's fallback before Phase 8 artefacts exist).
    """

    def __init__(self, ngram_range=(1, 2), min_df=2, max_df=0.9, sublinear_tf=True):
        self.params = dict(ngram_range=ngram_range, min_df=min_df, max_df=max_df,
                           sublinear_tf=sublinear_tf, stop_words="english",
                           token_pattern=r"(?u)(?<![a-z0-9+#])[a-z0-9][a-z0-9+#./\-]*")
        self.vectorizer: TfidfVectorizer | None = None
        self.mode = "unfitted"

    def fit(self, background_corpus: list[str]) -> "TfidfMatcher":
        """Estimate vocabulary and IDF on a background corpus.

        Inputs: list of resume and JD texts from TRAINING data only.
        Outputs: self.
        Assumptions: the corpus is large enough for min_df=2 to be meaningful
            (hundreds of documents). For tiny corpora lower min_df.
        """
        docs = [lexical_normalize(d) for d in background_corpus]
        params = dict(self.params)
        if len(docs) < 20:
            params["min_df"], params["max_df"] = 1, 1.0
        self.vectorizer = TfidfVectorizer(**params).fit(docs)
        self.mode = "background_idf"
        return self

    def similarity(self, resume_text: str, jd_text: str) -> float:
        """Cosine similarity in [0, 1] between a resume and a JD.

        If the matcher was never fitted, falls back to sublinear term-frequency
        vectors without IDF and sets mode="tf_only"; the app labels this.
        """
        a, b = lexical_normalize(resume_text), lexical_normalize(jd_text)
        if self.vectorizer is None:
            p = dict(self.params, min_df=1, max_df=1.0, use_idf=False)
            vec = TfidfVectorizer(**p).fit([a, b])
            self.mode = "tf_only"
        else:
            vec = self.vectorizer
        m = vec.transform([a, b])
        num = m[0].multiply(m[1]).sum()
        den = np.sqrt(m[0].multiply(m[0]).sum() * m[1].multiply(m[1]).sum())
        return float(num / den) if den else 0.0

    def top_jd_terms(self, jd_text: str, k: int = 15) -> list[str]:
        """Highest-weighted JD terms; used for the important-keyword features.

        Requires a fitted vectorizer (background IDF); returns [] otherwise, so
        keyword features fall back to frequency-based terms.
        """
        if self.vectorizer is None:
            return []
        row = self.vectorizer.transform([lexical_normalize(jd_text)])
        if row.nnz == 0:
            return []
        vocab = np.array(self.vectorizer.get_feature_names_out())
        idx = row.indices[np.argsort(-row.data)][:k]
        return vocab[idx].tolist()

    def save(self, path: Path | str) -> None:
        joblib.dump({"vectorizer": self.vectorizer, "params": self.params, "mode": self.mode}, path)

    @classmethod
    def load(cls, path: Path | str) -> "TfidfMatcher":
        obj = joblib.load(path)
        m = cls()
        m.params, m.vectorizer, m.mode = obj["params"], obj["vectorizer"], obj["mode"]
        return m


# ------------------------------------------------------------ extra lexical baselines

def char_ngram_similarity(resumes: list[str], jds: list[str], fit_corpus: list[str],
                          ngram_range=(3, 5)) -> np.ndarray:
    """Cosine similarity of character n-gram TF-IDF vectors, shape [n_resumes, n_jds].

    The representation Vanetik & Kogan (2023) found strongest on the Study 1 data
    (they used L1 distance; cosine is used here for comparability with the other
    scorers). IDF from `fit_corpus` (collection statistics, no labels).
    """
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=ngram_range, sublinear_tf=True, min_df=1)
    vec.fit([lexical_normalize(t) for t in fit_corpus])
    R = vec.transform([lexical_normalize(t) for t in resumes])
    J = vec.transform([lexical_normalize(t) for t in jds])
    return (R @ J.T).toarray()


def bm25_scores(query: str, docs: list[str], k1: float = 1.5, b: float = 0.75) -> np.ndarray:
    """Okapi BM25 score of each doc for a query (Robertson et al., 1995), with the
    non-negative IDF variant log(1 + (N - n + 0.5)/(n + 0.5)).

    Here the resume is the query and the vacancies are the collection, as in the
    vacancy-ranking task. Tokens: lexical_normalize + English stop-word removal.
    """
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
    tok = lambda t: [w for w in lexical_normalize(t).split() if w not in ENGLISH_STOP_WORDS]
    D = [tok(d) for d in docs]
    N, avgdl = len(D), np.mean([len(d) for d in D]) or 1.0
    from collections import Counter
    df = Counter(w for d in D for w in set(d))
    q = Counter(tok(query))
    scores = np.zeros(N)
    for i, d in enumerate(D):
        tf = Counter(d)
        for w, qf in q.items():
            if w not in tf:
                continue
            idf = np.log(1 + (N - df[w] + 0.5) / (df[w] + 0.5))
            f = tf[w]
            scores[i] += idf * f * (k1 + 1) / (f + k1 * (1 - b + b * len(d) / avgdl))
    return scores
