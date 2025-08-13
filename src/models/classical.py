from typing import Dict, Tuple
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

def make_estimator(kind: str = "logistic"):
    if kind == "logistic":
        return LogisticRegression(max_iter=1000, n_jobs=None)
    elif kind == "linear_svm":
        return LinearSVC()
    raise ValueError("Unknown estimator kind")

def train_heads(X, ydict: Dict[str, np.ndarray], kind="logistic") -> Dict[str, Pipeline]:
    heads = {}
    for task, y in ydict.items():
        est = make_estimator(kind)
        heads[task] = est.fit(X, y)
    return heads

def predict_heads(heads: Dict[str, Pipeline], X) -> Dict[str, np.ndarray]:
    preds = {}
    for task, est in heads.items():
        if hasattr(est, "decision_function"):
            preds[task] = est.decision_function(X)
        elif hasattr(est, "predict_proba"):
            preds[task] = est.predict_proba(X)[:,1] if est.predict_proba(X).shape[1] == 2 else est.predict_proba(X)
        else:
            preds[task] = est.predict(X)
    return preds
