# Thin wrapper: prefer SentenceTransformer as a practical skip-thought replacement
from typing import List
import numpy as np
try:
    from sentence_transformers import SentenceTransformer
    _MODEL = SentenceTransformer("all-MiniLM-L6-v2")
except Exception:
    _MODEL = None

def encode(texts: List[str]) -> np.ndarray:
    if _MODEL is None:
        # Fallback: random features (deterministic)
        rng = np.random.default_rng(42)
        return rng.normal(size=(len(texts), 384))
    return np.array(_MODEL.encode(texts, show_progress_bar=False))
