from typing import List, Dict
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

class TFIDFFeatures:
    def __init__(self, max_features=20000, ngram_range=(1,2)):
        self.vec = TfidfVectorizer(max_features=max_features, ngram_range=ngram_range, lowercase=True, stop_words="english")
    def fit_transform(self, texts: List[str]):
        return self.vec.fit_transform(texts)
    def transform(self, texts: List[str]):
        return self.vec.transform(texts)
