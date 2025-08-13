import pandas as pd
try:
    import spacy
    _NLP = spacy.load("en_core_web_sm")
except Exception:
    _NLP = None

class EntityFeatures:
    def __init__(self):
        self.enabled = _NLP is not None
    def transform(self, texts):
        # Simple bag of entity labels counts
        cols = ['PER','ORG','GPE','LOC','DATE','NORP','EVENT','WORK_OF_ART','LAW','LANGUAGE','PRODUCT']
        rows = []
        for t in texts:
            counts = {c:0 for c in cols}
            if self.enabled and isinstance(t,str):
                doc = _NLP(t)
                for ent in doc.ents:
                    lbl = ent.label_
                    if lbl in counts:
                        counts[lbl]+=1
            rows.append([counts[c] for c in cols])
        return pd.DataFrame(rows, columns=[f'ner_{c.lower()}' for c in cols])
