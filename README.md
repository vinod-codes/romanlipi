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
pip install -r requirements.txt
python prepare_data.py   # builds data/dataset.csv (downloads the corpus + 20 Newsgroups)
python train.py          # trains in ~35 seconds on CPU, saves model.joblib + metrics
python predict.py "nange oota beku" "sapadu ready ah"
```

Run `python predict.py` with no arguments for interactive mode. Python 3.12; dependencies are pinned in `requirements.txt`. Needs internet once, for the dataset download. The trained `model.joblib` is not committed to git — `train.py` regenerates it (a pickle from an unknown source should never be loaded blindly, so the repo ships the training code, not the binary).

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
"sapadu ready ah"          -> Kannada    (63%)  <- WRONG, should be Tamil
"super movie bro"          -> Kannada    (100%) <- English words, but this
                                                   phrasing is common in
                                                   Kannada YouTube comments
"ok"                       -> Malayalam  (52%)  <- too short to tell
```

## Results (measured, 14 Dec 2026)

Trained on 12,800 rows, tested on 3,200 unseen rows (800 per language), single run. The dataset is scrubbed before training: email addresses and phone numbers in the source texts are replaced with `[EMAIL]` / `[PHONE]` placeholders (see `prepare_data.py`), so no real addresses or numbers are committed.

**Test accuracy: 96.72%.**

| Language | Precision | Recall | F1 | Test rows |
|---|---|---|---|---|
| English | 0.9912 | 0.9838 | 0.9875 | 800 |
| Kannada | 0.9352 | 0.9738 | 0.9541 | 800 |
| Malayalam | 0.9786 | 0.9712 | 0.9749 | 800 |
| Tamil | 0.9653 | 0.9400 | 0.9525 | 800 |

Confusion matrix (rows = true language, columns = predicted):

| True \ Predicted | English | Kannada | Malayalam | Tamil |
|---|---|---:|---:|---:|
| **English** | 787 | 13 | 0 | 0 |
| **Kannada** | 1 | 779 | 4 | 16 |
| **Malayalam** | 1 | 12 | 777 | 10 |
| **Tamil** | 5 | 30 | 13 | 752 |

English is almost never confused with anything (only 12 of its 800 test rows went to Kannada — short English words like "bro" and "super" are common in Kannada comments too). The biggest mix-up is Tamil ↔ Kannada: 30 Tamil sentences were called Kannada and 16 Kannada sentences were called Tamil.

![Confusion matrix on the 3,200-row test set](results/confusion_matrix.png)

No hyperparameter grid search was run; `C=10` was a reasonable starting value. A small grid search over `C` and the n-gram range is the obvious next experiment.

## Data

- **Kannada, Tamil, Malayalam:** DravidianCodeMix (Chakravarthi et al., 2020) — YouTube comments, mostly in Roman script. Rows flagged "not-Tamil" / "not-malayalam" / "not-Kannada" were dropped, native-script rows were dropped, texts under 10 characters were dropped.
- **English:** a subset of sklearn's 20 Newsgroups, each post truncated to its first 300 characters so English examples are short like the comments (otherwise the model could cheat by learning text length instead of language).
- **Final dataset:** 16,000 rows — exactly 4,000 per language. Kannada is the smallest usable pool (4,366 Roman rows after cleaning), so 4,000 per class is the largest round number that keeps the classes balanced. See `data/DATA_SOURCES.md` for the full breakdown.

## Tech stack

| Layer | Technology | Why |
|---|---|---|
| Features | Character n-gram TF-IDF (3–5) | Romanised spelling is messy; letter chunks stay similar |
| Model | Logistic regression | Old, fast, explainable — beats the need for a neural network here |
| Data | DravidianCodeMix + 20 Newsgroups | Real Roman-script comments, not a toy set |

## Project structure

```text
romanlipi/
├── prepare_data.py        # downloads corpus, cleans, samples 4,000/class
├── train.py               # char n-gram TF-IDF + logistic regression, evaluation
├── predict.py             # CLI / interactive prediction with all four scores
├── data/
│   └── DATA_SOURCES.md    # sources, cleaning rules, row counts
├── results/
│   ├── metrics.json           # test accuracy 0.9672, per-class scores, confusion matrix
│   └── confusion_matrix.png
└── README.md
```

`data/dataset.csv` (the scrubbed, sampled dataset) is committed so the results can be checked without the corpus download. `model.joblib` and `data/raw/` are not committed — the dataset is rebuilt by `prepare_data.py` and the model by `train.py`.

## Testing

There are no automated tests in this repo. Results are verified by re-running `train.py`, which prints the test accuracy, the per-class report and the confusion matrix and writes them to `results/metrics.json` — the numbers in this README come from that run.

## Limits

- **Code-mixed sentences confuse it.** "super movie bro" is English words, but the model says Kannada with 100% confidence — because that exact phrasing is all over Kannada YouTube comments. The model learned the *comments*, not the dictionary.
- **Very short texts are hard.** "ok" gets a coin-flip answer (Malayalam 52%). Two letters carry almost no language fingerprint.
- **Tamil and Malayalam share many words** (both are Dravidian languages with overlapping vocabulary), and Tamil and Kannada share Roman spelling habits — the confusion matrix shows these are the real error pairs.
- **The training data is YouTube comments**, so the model knows film-fan slang ("padam", "super", "bro") far better than formal writing. A formal Tamil sentence may score lower than a casual one.
- **Only four languages.** Hindi, Telugu and other Romanised Indian languages are not covered — adding them is just more data in the same pipeline.
- **English comes from 20 Newsgroups** (1990s newsgroup posts), not from modern chat text, so its idea of "English" is slightly dated.
- Runs locally only; not deployed anywhere.

## What I learned

- **Character n-grams:** instead of splitting text into whole words, you slide a small window across the letters ("sapadu" becomes "sap", "apa", "pad", "adu", …). For language ID this beats whole words, because Romanised spelling is messy — the same word is spelled five different ways, but its letter chunks stay similar.
- **TF-IDF:** a way to turn text into numbers. TF counts how often a chunk appears in this sentence; IDF lowers the score of chunks that appear in *every* sentence (like "a" or "th"), so the rare, distinctive chunks matter most.
- **Logistic regression:** a simple classifier that learns one weight per chunk per language — "if I see 'zh' a lot, lean Tamil; if I see 'beku', lean Kannada" — and turns the weighted sum into a probability for each language. It is old, fast, explainable, and for this task it beats the need for any neural network.
- **Confusion matrix:** a table that shows not just *how often* the model is wrong, but *which* languages it mixes up. The accuracy alone (96.72%) hides the story; the matrix shows Tamil and Kannada are the pair that actually confuse each other, which tells you exactly where to improve.

## Contributing

Personal learning project by Vinod Guruswamy. Issues and suggestions are welcome.

## License

MIT — see [LICENSE](LICENSE). Built 3 Dec 2026.
