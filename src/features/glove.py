import numpy as np
from typing import Dict

def load_glove(path: str) -> Dict[str, np.ndarray]:
    emb = {}
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.rstrip().split(' ')
            word = parts[0]
            vec = np.array(list(map(float, parts[1:])), dtype=np.float32)
            emb[word]=vec
    return emb

def average_glove(texts, glove, dim: int):
    out = []
    for t in texts:
        words = (t or "").lower().split()
        vecs = [glove[w] for w in words if w in glove]
        if vecs:
            out.append(np.mean(vecs, axis=0))
        else:
            out.append(np.zeros(dim, dtype=np.float32))
    return np.vstack(out)
