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

## How it works

The classic language-identification recipe, no deep learning, no APIs:

1. **Character n-gram TF-IDF** (`analyzer='char_wb'`, n-grams of 3–5 characters) — the text is broken into overlapping chunks of 3, 4 and 5 letters, each scored by how distinctive it is.
2. **Logistic regression** on top of those scores — it learns which letter-chunks vote for which language.

Why character n-grams work, in plain words: every language has favourite letter combinations. Tamil written in Roman letters loves "zh", "nga", "da"; Kannada loves "beku", "illa", "nange"; Malayalam loves "alle", "aanu", "chetta"; English loves "the", "ing", "tion". A single word can be shared between languages ("super" shows up everywhere), but the *pattern of letter chunks across a whole sentence* is a fingerprint of the language, even when spelling is inconsistent.

## Features

| Feature | What it does |
|---|---|
| Character n-gram TF-IDF | Letter-chunk fingerprint per language, robust to inconsistent Roman spelling |
| Logistic regression (C=10) | One weight per chunk per language; fast, explainable, no neural network needed |
| Balanced 4-language dataset | Exactly 4,000 rows per language, so no language wins by being more common |
| Roman-script check | `prepare_data.py` drops native-script rows and texts under 10 characters |
| Confusion matrix + plot | Shows *which* languages get mixed up, not just how often |
| CLI + interactive prediction | Sentences from the command line, or a typing loop, with all four scores shown |

## Example output

Demo outputs from the real model, including the misses:

```text
"nange oota beku"          -> Kannada    (99%)
"enthina ingane cheyyunne" -> Malayalam  (98%)
"how are you doing today"  -> English    (74%)
"sapadu ready ah"          -> Kannada    (64%)  <- WRONG, should be Tamil
"super movie bro"          -> Kannada    (100%) <- English words, but this
                                                   phrasing is common in
                                                   Kannada YouTube comments
"ok"                       -> Malayalam  (52%)  <- too short to tell
```

## Results (measured, 3 Dec 2026)

Trained on 12,800 rows, tested on 3,200 unseen rows (800 per language), single run.

**Test accuracy: 96.78%.**

| Language | Precision | Recall | F1 | Test rows |
|---|---|---|---|---|
| English | 0.9937 | 0.9838 | 0.9887 | 800 |
| Kannada | 0.9352 | 0.9738 | 0.9541 | 800 |
| Malayalam | 0.9786 | 0.9700 | 0.9743 | 800 |
| Tamil | 0.9655 | 0.9437 | 0.9545 | 800 |

Confusion matrix (rows = true language, columns = predicted):

| True \ Predicted | English | Kannada | Malayalam | Tamil |
|---|---|---:|---:|---:|
| **English** | 787 | 13 | 0 | 0 |
| **Kannada** | 1 | 779 | 4 | 16 |
| **Malayalam** | 0 | 13 | 776 | 11 |
| **Tamil** | 4 | 28 | 13 | 755 |

English is almost never confused with anything (only 13 of its 800 test rows went to Kannada — short English words like "bro" and "super" are common in Kannada comments too). The biggest mix-up is Tamil ↔ Kannada: 28 Tamil sentences were called Kannada and 16 Kannada sentences were called Tamil.

![Confusion matrix on the 3,200-row test set](results/confusion_matrix.png)

No hyperparameter grid search was run; `C=10` was a reasonable starting value. A small grid search over `C` and the n-gram range is the obvious next experiment.
