# Data sources — romanlipi

## Where the data came from

### Dravidian languages (Kannada, Tamil, Malayalam)

**DravidianCodeMix** (Chakravarthi et al., 2020) — YouTube comments in
Tamil, Malayalam and Kannada, mostly written in Roman (Latin) script.

- GitHub: https://github.com/bharathichezhiyan/DravidianCodeMix-Dataset
- Also archived as Zenodo record 4750858.
- File downloaded: `DravidianCodeMix-2020.zip` (10,793,728 bytes),
  kept here as `data/raw/DravidianCodeMix-2020.zip`.
- Files used (the *sentiment* files — the sentiment labels are ignored;
  only the comment text and the file it came from are used):
  - `DravidianCodeMix/tamil_sentiment_full.csv`
  - `DravidianCodeMix/mal_full_sentiment.tsv`
  - `DravidianCodeMix/kannada_sentiment.csv`

Cleaning applied (see `prepare_data.py`):
- Dropped rows the corpus creators flagged as not in that language
  (`not-Tamil`, `not-malayalam`, `not-Kannada`).
- Kept Roman-script rows only: no Tamil/Malayalam/Kannada Unicode
  characters, and at least 90% of letters plain Latin.
- Dropped texts shorter than 10 characters.

Usable Roman rows after cleaning:

| Language  | Rows in file | Usable Roman rows |
|-----------|-------------:|------------------:|
| Tamil     | 44,020       | 33,493            |
| Malayalam | 19,616       | 10,226            |
| Kannada   | 7,671        | 4,366             |

### English

**20 Newsgroups** via `sklearn.datasets.fetch_20newsgroups`
(train split, headers/footers/quotes removed). Each post was truncated
to its first 300 characters so English examples are short like the
YouTube comments (otherwise the model could learn "text length"
instead of language). 11,314 posts → 10,985 usable excerpts.

## Final sampled dataset — `data/dataset.csv`

Kannada is the smallest pool (4,366 usable rows), so every language
was sampled down to **4,000 rows** to keep the classes exactly
balanced: 16,000 rows total (4,000 × English, Kannada, Malayalam,
Tamil), shuffled, random seed 42. Columns: `text, language`.

Reproduce it with: `python prepare_data.py`
