"""Download the all-MiniLM-L6-v2 ONNX export, verify it, and install it in models/minilm.

Source: npm package @xcidos/genesis-memory-model (Apache-2.0 redistribution of
sentence-transformers/all-MiniLM-L6-v2, pinned upstream revision). The files are
accepted only if (1) their SHA-256 matches src/config.py and (2) the model
reproduces the similarity matrix published in the sentence-transformers
quickstart. If you have Hugging Face access you may instead use
`pip install sentence-transformers`; the pipeline then uses SbertEncoder.

Usage:  python scripts/fetch_minilm.py
"""
import hashlib
import io
import json
import sys
import tarfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import config  # noqa: E402

PACKAGE = "@xcidos/genesis-memory-model"
MEMBERS = {"package/onnx/model.onnx": "model.onnx", "package/tokenizer.json": "tokenizer.json"}


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main():
    meta = json.load(urllib.request.urlopen(f"https://registry.npmjs.org/{PACKAGE}"))
    version = meta["dist-tags"]["latest"]
    url = meta["versions"][version]["dist"]["tarball"]
    print(f"downloading {PACKAGE}@{version}")
    blob = urllib.request.urlopen(url).read()
    config.MINILM_DIR.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as tar:
        for member, target in MEMBERS.items():
            data = tar.extractfile(member).read()
            if sha256(data) != config.MINILM_SHA256[target]:
                sys.exit(f"SHA-256 mismatch for {target}; refusing to install.")
            (config.MINILM_DIR / target).write_bytes(data)
            print(f"  {target}: hash verified")

    import numpy as np
    from src.semantic_matcher import OnnxMiniLMEncoder
    e = OnnxMiniLMEncoder().encode(["The weather is lovely today.", "It's so sunny outside!",
                                    "He drove to the stadium."])
    published = np.array([[1.0, 0.6660, 0.1046], [0.6660, 1.0, 0.1411], [0.1046, 0.1411, 1.0]])
    err = np.abs(np.round(e @ e.T, 4) - published).max()
    if err > 1e-4:
        sys.exit(f"Reference check failed (max deviation {err:.4f}).")
    print("reference similarities reproduced; model installed in", config.MINILM_DIR)


if __name__ == "__main__":
    main()
