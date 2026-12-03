# romanlipi — which Indian language is this sentence?

*"Lipi" means script.* Millions of Indians type their mother tongue in English (Roman) letters every day — on WhatsApp, YouTube comments, Instagram. **romanlipi** looks at a sentence typed that way and tells you which language it is: **Kannada, Tamil, Malayalam or English**.

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![scikit-learn 1.9.1](https://img.shields.io/badge/scikit--learn-1.9.1-orange.svg)](https://scikit-learn.org/)

```text
$ python predict.py "nange oota beku" "sapadu ready ah"
"nange oota beku"  -> KANNADA  (confidence 99%)
"sapadu ready ah"  -> KANNADA  (confidence 64%)   # wrong — should be Tamil
```

## What it is

Romanised Indian language identification is a real, everyday problem that almost no fresher project touches. Most language detectors only work on native scripts (ಕನ್ನಡ, தமிழ், മലയാളം) — they are useless the moment someone types in Roman letters, which is how people actually type on their phones.

This is **not** sentiment analysis, even though it draws on the same public corpus: the DravidianCodeMix dataset was built to judge whether a comment is positive or negative. romanlipi ignores the sentiment labels completely and uses only the comment text and the file it came from (which tells us the language) to answer a different question — *which language is this?*

## Quick start

```bash
python prepare_data.py   # builds data/dataset.csv (downloads the corpus + 20 Newsgroups)
python train.py          # trains in ~35 seconds on CPU, saves model.joblib + metrics
python predict.py "nange oota beku" "sapadu ready ah"
```

Run `python predict.py` with no arguments for interactive mode. Python 3.12 with scikit-learn 1.9.1, pandas, numpy, matplotlib. Needs internet once, for the dataset download.
