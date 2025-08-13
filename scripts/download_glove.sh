#!/usr/bin/env bash
# Example: bash scripts/download_glove.sh  
# Downloads GloVe 6B to ./data/glove/
mkdir -p data/glove && cd data/glove
wget https://nlp.stanford.edu/data/glove.6B.zip
unzip glove.6B.zip
