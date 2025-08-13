# Datasets & Expected Schemas

This repo expects **CSV** files with at least the following columns:

- `text`: the article title or body (string)
- `headline` (optional): headline text (string)
- `source` (optional): publisher name/URL
- Labels (0/1 or categorical as specified per task):
  - `label_fake` in {0,1}
  - `label_clickbait` in {0,1}
  - `label_stance` in {against, favor, discuss, unrelated} (will be encoded)
  - `label_bias` in {left, center, right} (or other schema; see config)

Update paths in your `.yaml` config to point to your dataset(s).
