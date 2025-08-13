import pandas as pd
import textstat

class ReadabilityFeatures:
    def transform(self, texts):
        rows = []
        for t in texts:
            t = t if isinstance(t,str) else ""
            rows.append([
                textstat.flesch_reading_ease(t),
                textstat.smog_index(t),
                textstat.automated_readability_index(t),
                textstat.char_count(t, ignore_spaces=True),
                textstat.lexicon_count(t, removepunct=True),
                textstat.avg_sentence_length(t)
            ])
        return pd.DataFrame(rows, columns=['read_fre','read_smog','read_ari','char_count','lex_count','avg_sent_len'])
