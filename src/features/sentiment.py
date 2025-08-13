import pandas as pd
from nltk.sentiment import SentimentIntensityAnalyzer
import nltk

class SentimentFeatures:
    def __init__(self):
        try:
            nltk.data.find('sentiment/vader_lexicon.zip')
        except LookupError:
            nltk.download('vader_lexicon')
        self.analyzer = SentimentIntensityAnalyzer()
    def transform(self, texts):
        rows = []
        for t in texts:
            s = self.analyzer.polarity_scores(t if isinstance(t,str) else "")
            rows.append([s['neg'], s['neu'], s['pos'], s['compound']])
        return pd.DataFrame(rows, columns=['sent_neg','sent_neu','sent_pos','sent_comp'])
