import argparse, os, yaml, numpy as np, pandas as pd
from scipy.sparse import hstack
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, roc_auc_score, confusion_matrix, roc_curve
from src.utils import set_seed, stratified_split, save_json, encode_labels
from src.features.tfidf import TFIDFFeatures
from src.features.sentiment import SentimentFeatures
from src.features.entities import EntityFeatures
from src.features.readability import ReadabilityFeatures
from src.models.classical import train_heads

def build_features(cfg, df_train, df_val, text_col):
    mats = []
    tfidf = None
    if cfg["features"].get("use_tfidf", True):
        tfidf = TFIDFFeatures(**cfg["features"].get("tfidf", {}))
        Xtr = tfidf.fit_transform(df_train[text_col].tolist())
        Xva = tfidf.transform(df_val[text_col].tolist())
        mats.append((Xtr, Xva))

    if cfg["features"].get("use_sentiment", False):
        sent = SentimentFeatures()
        Xtr = sent.transform(df_train[text_col].tolist())
        Xva = sent.transform(df_val[text_col].tolist())
        mats.append((Xtr.values, Xva.values))

    if cfg["features"].get("use_entities", False):
        ent = EntityFeatures()
        Xtr = ent.transform(df_train[text_col].tolist())
        Xva = ent.transform(df_val[text_col].tolist())
        mats.append((Xtr.values, Xva.values))

    if cfg["features"].get("use_readability", False):
        rea = ReadabilityFeatures()
        Xtr = rea.transform(df_train[text_col].tolist())
        Xva = rea.transform(df_val[text_col].tolist())
        mats.append((Xtr.values, Xva.values))

    # hstack sparse/dense
    Xtr_parts, Xva_parts = zip(*mats)
    from scipy.sparse import issparse, csr_matrix
    def to_sparse(x):
        return x if issparse(x) else csr_matrix(x)
    Xtr = to_sparse(Xtr_parts[0])
    Xva = to_sparse(Xva_parts[0])
    for i in range(1, len(Xtr_parts)):
        Xtr = hstack([Xtr, to_sparse(Xtr_parts[i])])
        Xva = hstack([Xva, to_sparse(Xva_parts[i])])
    return Xtr, Xva, tfidf

def main(args):
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    set_seed(cfg.get("seed", 42))

    df = pd.read_csv(cfg["data"]["csv_path"]).dropna()
    text_col = cfg["data"]["text_col"]
    labels_cfg = cfg["data"]["labels"]
    df_train, df_val = stratified_split(df, label_col=labels_cfg.get("fake", None), train_size=cfg["data"].get("train_size",0.8), seed=cfg.get("seed",42))

    # Encode categorical labels if needed
    ytrain = {}
    yval = {}
    label_maps = {}
    for task, col in labels_cfg.items():
        if col not in df.columns:
            continue
        if df[col].dtype == 'O':
            enc_tr, mapping = None, None
            enc_tr = df_train[col].astype(str)
            enc_va = df_val[col].astype(str)
            classes = sorted(set(df[col].astype(str)))
            mapping = {c:i for i,c in enumerate(classes)}
            ytrain[task] = enc_tr.map(mapping).values
            yval[task] = enc_va.map(mapping).values
            label_maps[task] = mapping
        else:
            ytrain[task] = df_train[col].values
            yval[task] = df_val[col].values

    Xtr, Xva, tfidf = build_features(cfg, df_train, df_val, text_col)

    # Train sklearn heads
    kind = cfg["models"]["sklearn"]["estimator"]
    heads = train_heads(Xtr, ytrain, kind=kind)

    # Evaluate
    metrics = {}
    for task in yval:
        # Get predicted labels from decision function/logits if available
        est = heads[task]
        if hasattr(est, "decision_function"):
            scores = est.decision_function(Xva)
            if scores.ndim == 1:
                preds = (scores > 0).astype(int)
            else:
                preds = scores.argmax(axis=1)
        else:
            preds = est.predict(Xva)
            scores = getattr(est, "predict_proba", lambda X: None)(Xva)
        f1 = f1_score(yval[task], preds, average="macro")
        try:
            if scores is not None and hasattr(scores, "shape") and scores.shape[1] > 1:
                auc = roc_auc_score(yval[task], scores, multi_class="ovo")
            else:
                auc = roc_auc_score(yval[task], preds)
        except Exception:
            auc = float("nan")
        cm = confusion_matrix(yval[task], preds).tolist()
        metrics[task] = {"f1": float(f1), "roc_auc": float(auc), "confusion_matrix": cm}

    out_dir = os.path.join(cfg["output_dir"], cfg["run_name"])
    os.makedirs(out_dir, exist_ok=True)
    save_json(metrics, os.path.join(out_dir, "metrics.json"))
    print(metrics)

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, required=True)
    main(p.parse_args())
