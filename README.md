# Fake News & Bias Analyzer (Spring 2024)

Multitask NLP project to detect **fake news**, **clickbait**, **stance**, and **media bias** using a blend of **statistical** and **neural** features:

- TF‑IDF, sentiment (VADER), named entities (spaCy), readability (textstat)
- GloVe embeddings + BiLSTM
- Skip‑thought vectors (with a practical fallback to Sentence‑BERT embeddings)
- Fine‑tuning **BERT/RoBERTa** for bias detection
- Multitask setups with shared encoders + task‑specific heads
- Evaluated with **F1**, **ROC‑AUC**, and **confusion matrices**

> This repo ships with a tiny synthetic dataset so you can run the pipeline end‑to‑end immediately. Swap in real datasets when ready (see `DATASETS.md`).

---

## Quickstart

```bash
# (1) Create env (optional)
python -m venv .venv && source .venv/bin/activate  # Windows: .venv\Scripts\activate

# (2) Install
pip install -r requirements.txt

# (3) First run on toy data (multitask using TF-IDF + sklearn heads)
python src/train.py --config configs/baseline_tfidf.yaml

# (4) Evaluate
python src/evaluate.py --config configs/baseline_tfidf.yaml

# (5) Bias detection with RoBERTa fine‑tune (toy run)
python src/models/bert_finetune.py --config configs/bias_roberta.yaml
```

Outputs are written to `runs/<run_name>` with artifacts: metrics JSON, confusion matrices, and model checkpoints.

---

## Repo layout

```
fake-news-bias-analyzer/
├─ configs/
│  ├─ baseline_tfidf.yaml         # Multitask TF-IDF + sklearn heads
│  └─ bias_roberta.yaml           # RoBERTa fine-tuning for bias
├─ data/
│  ├─ sample.csv                  # Tiny synthetic dataset for 4 tasks
│  └─ README.md
├─ src/
│  ├─ features/                   # Feature builders
│  │  ├─ tfidf.py
│  │  ├─ sentiment.py
│  │  ├─ entities.py
│  │  ├─ readability.py
│  │  ├─ glove.py
│  │  └─ skipthought.py
│  ├─ models/
│  │  ├─ classical.py             # LR/SVM heads (sklearn)
│  │  ├─ bilstm_glove.py          # BiLSTM over GloVe
│  │  ├─ multitask.py             # Shared encoder + task heads (PyTorch)
│  │  └─ bert_finetune.py         # BERT/RoBERTa fine‑tune for bias
│  ├─ utils.py
│  ├─ train.py
│  ├─ evaluate.py
│  └─ infer.py
├─ scripts/
│  └─ download_glove.sh
├─ notebooks/                     # Optional: exploration (empty by default)
├─ requirements.txt
├─ DATASETS.md
├─ LICENSE
└─ .gitignore
```

---

## Datasets (suggested)

- **Fake news**: LIAR, FNC-1, FakeNewsNet
- **Clickbait**: Clickbait17, Webis Clickbait
- **Stance**: FNC-1 stance labels, SemEval stance tasks
- **Bias**: MBIC/MBFC-labeled corpora, AllSides articles (scrape responsibly)

See `DATASETS.md` for pointers and expected CSV schema.

---

## Notes on Skip‑Thought

Original skip‑thoughts are heavyweight and unmaintained. This repo provides a **drop‑in fallback to Sentence‑BERT** for sentence embeddings under the same interface. If you truly need original skip‑thoughts, see comments in `src/features/skipthought.py`.

---

## Citation

If this helps, please ⭐ and cite in your resume/projects as:

> *Fake News and Bias Analyzer (Python; TF‑IDF, GloVe, BERT; Spring 2024)* — Multitask detection of fake news, clickbait, stance, and bias using neural + statistical features; fine‑tuned RoBERTa for bias; metrics: F1, ROC‑AUC, confusion matrix.
# Fake News & Bias Analyzer
