import argparse, os, numpy as np, pandas as pd, torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer
from datasets import Dataset
from sklearn.metrics import f1_score, roc_auc_score, confusion_matrix
from src.utils import set_seed, save_json
import yaml

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = logits.argmax(-1)
    f1 = f1_score(labels, preds, average="macro")
    try:
        # roc-auc for multi-class via ovo
        auc = roc_auc_score(labels, logits, multi_class="ovo")
    except Exception:
        auc = float("nan")
    cm = confusion_matrix(labels, preds).tolist()
    return {"f1": f1, "roc_auc": auc, "confusion_matrix": cm}

def main(args):
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    set_seed(cfg.get("seed", 42))

    df = pd.read_csv(cfg["data"]["csv_path"])
    text_col = cfg["data"]["text_col"]
    label_col = cfg["data"]["label_col"]
    label_map = cfg["data"]["label_map"]
    df = df[[text_col, label_col]].dropna()
    df[label_col] = df[label_col].map(label_map)

    ds = Dataset.from_pandas(df, preserve_index=False).train_test_split(test_size=0.2, seed=cfg.get("seed",42))

    model_name = cfg["model"]["pretrained"]
    tok = AutoTokenizer.from_pretrained(model_name)
    def tok_fn(batch):
        return tok(batch[text_col], truncation=True, max_length=cfg["model"]["max_length"])
    ds = ds.map(tok_fn, batched=True)

    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=len(set(df[label_col])))

    args_tr = TrainingArguments(
        output_dir=os.path.join(cfg["output_dir"], cfg["run_name"]),
        per_device_train_batch_size=cfg["model"]["batch_size"],
        per_device_eval_batch_size=cfg["model"]["batch_size"],
        learning_rate=cfg["model"]["lr"],
        num_train_epochs=cfg["model"]["epochs"],
        weight_decay=cfg["model"]["weight_decay"],
        evaluation_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        report_to=[],
        logging_steps=10
    )

    trainer = Trainer(
        model=model,
        args=args_tr,
        train_dataset=ds["train"],
        eval_dataset=ds["test"],
        tokenizer=tok,
        compute_metrics=compute_metrics
    )

    trainer.train()
    metrics = trainer.evaluate()
    out_dir = os.path.join(cfg["output_dir"], cfg["run_name"])
    os.makedirs(out_dir, exist_ok=True)
    save_json(metrics, os.path.join(out_dir, "bias_roberta_metrics.json"))
    print(metrics)

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, required=True)
    main(p.parse_args())
