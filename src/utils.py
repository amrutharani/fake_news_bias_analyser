import os
import json
import random
import numpy as np
import pandas as pd
from typing import Dict, Any
from sklearn.model_selection import train_test_split

def set_seed(seed: int = 42):
    import torch
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def stratified_split(df: pd.DataFrame, label_col: str, train_size: float = 0.8, seed: int = 42):
    if label_col in df.columns:
        return train_test_split(df, test_size=1-train_size, random_state=seed, stratify=df[label_col])
    else:
        return train_test_split(df, test_size=1-train_size, random_state=seed)

def save_json(obj: Dict[str, Any], path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)

def encode_labels(series, mapping: Dict[str, int] = None):
    if mapping is not None:
        return series.map(mapping)
    if series.dtype == 'O':
        cats = {c:i for i,c in enumerate(sorted(series.unique()))}
        return series.map(cats), cats
    return series, None
