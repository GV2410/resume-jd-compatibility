"""Verifies the local all-MiniLM-L6-v2 ONNX export against the similarity
matrix published in the sentence-transformers quickstart documentation."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import config  # noqa: E402

pytestmark = pytest.mark.skipif(not (config.MINILM_DIR / "model.onnx").exists(),
                                reason="run scripts/fetch_minilm.py first")


def test_reproduces_published_similarities():
    from src.semantic_matcher import OnnxMiniLMEncoder
    enc = OnnxMiniLMEncoder()
    e = enc.encode(["The weather is lovely today.", "It's so sunny outside!", "He drove to the stadium."])
    published = np.array([[1.0, 0.6660, 0.1046], [0.6660, 1.0, 0.1411], [0.1046, 0.1411, 1.0]])
    assert np.abs(np.round(e @ e.T, 4) - published).max() < 1e-4
    assert enc.token_length("word " * 400) > 256          # truncation audit sees full length
