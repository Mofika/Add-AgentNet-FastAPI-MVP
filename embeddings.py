import hashlib
import os
import re

import numpy as np

STOP = {
    "the", "and", "on", "all", "a", "an", "of", "for", "to", "in", "with",
    "offer", "offers", "announcement", "update", "new",
}

_model = None  # None = not loaded yet, False = unavailable


def norm_tokens(text: str) -> set:
    """Lowercase, split on non-alphanumerics, crude plural stemming, drop stopwords."""
    out = set()
    for t in re.split(r"[^a-z0-9]+", text.lower()):
        if not t or t in STOP:
            continue
        if len(t) > 3 and t.endswith("s"):
            t = t[:-1]
        out.add(t)
    return out


def _load_model():
    global _model
    if _model is None:
        if os.getenv("USE_ST", "0") == "1":
            try:
                from sentence_transformers import SentenceTransformer
                _model = SentenceTransformer("all-MiniLM-L6-v2")
            except Exception as e:
                print("[embeddings] sentence-transformers unavailable, using hash fallback:", e)
                _model = False
        else:
            _model = False
    return _model


def embed(text: str) -> list:
    model = _load_model()
    if model:
        v = model.encode(text, normalize_embeddings=True)
        return [float(x) for x in v]
    # Fallback: hashed bag-of-words (no download, deterministic, weak semantics)
    dim = 256
    v = np.zeros(dim)
    for tok in norm_tokens(text):
        h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
        v[h % dim] += 1.0 if (h >> 8) % 2 == 0 else -1.0
    n = np.linalg.norm(v)
    if n > 0:
        v = v / n
    return [float(x) for x in v]


def cosine(a: list, b: list) -> float:
    a, b = np.array(a), np.array(b)
    d = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / d) if d else 0.0
