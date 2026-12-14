"""
romanlipi — prepare_data.py
============================
Builds the balanced training dataset for romanlipi from public sources.

Sources
-------
1. DravidianCodeMix (Chakravarthi et al., 2020) — YouTube comments in
   Tamil, Malayalam and Kannada, mostly written in Roman (Latin) script.
   Downloaded as DravidianCodeMix-2020.zip from
   https://github.com/bharathichezhiyan/DravidianCodeMix-Dataset
   (also archived as Zenodo record 4750858).
   We use the *sentiment* files (tamil_sentiment_full.csv,
   mal_full_sentiment.tsv, kannada_sentiment.csv) and IGNORE the
   sentiment labels entirely — we only need the comment text and the
   file it came from, which tells us the language. This is a different
   task from sentiment analysis, built on the same public corpus.
2. 20 Newsgroups (sklearn.datasets.fetch_20newsgroups) — English
   newsgroup posts, used only for the English class.

Cleaning (why each step exists)
-------------------------------
- Drop rows labelled "not-Tamil" / "not-malayalam" / "not-Kannada":
  the corpus creators already flagged these as not being in that
  language, so keeping them would teach the model the wrong thing.
- Keep Roman-script rows only: drop any comment containing Tamil,
  Malayalam or Kannada Unicode characters, and require at least 90%
  of its letters to be plain Latin (a-z). The tool is about text
  typed in English letters, so native-script text does not belong
  in the training data.
- Drop texts shorter than 10 characters (too little signal).
- Scrub personal data: 20 Newsgroups post bodies contain historical
  third-party email addresses and phone numbers. Every text passes
  through scrub_pii(), which replaces email-shaped text with
  [EMAIL] and phone-shaped digit runs with [PHONE] before anything
  is written to disk. The committed dataset therefore carries no
  real addresses or numbers; the placeholders also stop the model
  from learning "contains an @ sign" as an English feature.

Sampling
--------
Kannada is the smallest usable pool (4,366 Roman rows after cleaning),
so we sample 4,000 rows per language — the largest round number that
keeps all four classes exactly balanced. English gets the same 4,000,
taken from the start of 20 Newsgroups posts truncated to 300
characters, so English examples are short like the comments instead
of full-length emails (otherwise the model could cheat by learning
"text length" instead of language).

Output: data/dataset.csv with columns `text,language`.
Random seed 42 everywhere, so the dataset is reproducible.
"""

import re
import unicodedata

import pandas as pd
from sklearn.datasets import fetch_20newsgroups

RAW = "data/raw/DravidianCodeMix"
N_PER_CLASS = 4_000
SEED = 42

# Unicode blocks for the three native scripts we must exclude.
NATIVE_RANGES = [
    ("\u0b80", "\u0bff"),  # Tamil
    ("\u0d00", "\u0d7f"),  # Malayalam
    ("\u0c80", "\u0cff"),  # Kannada
]


EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
# Phone-shaped runs: optional +, then 7+ digits possibly split by
# spaces, dashes, dots or parentheses. Short digit runs (years,
# scores) are left alone.
PHONE_RE = re.compile(r"\+?\d[\d\s().-]{5,}\d")


def scrub_pii(text):
    """Replace email addresses and phone numbers with placeholders."""
    text = EMAIL_RE.sub("[EMAIL]", text)

    def _phone(match):
        digits = sum(ch.isdigit() for ch in match.group(0))
        return "[PHONE]" if digits >= 7 else match.group(0)

    return PHONE_RE.sub(_phone, text)


def is_roman(text):
    """True if the text is (almost) all plain Latin letters."""
    if not isinstance(text, str):
        return False
    for lo, hi in NATIVE_RANGES:
        if any(lo <= ch <= hi for ch in text):
            return False
    letters = [ch for ch in text if ch.isalpha()]
    if len(letters) < 3:
        return False
    latin = sum(1 for ch in letters if ord(ch) < 128)
    return latin / len(letters) >= 0.9


def load_dravidian(path, not_label):
    """Load one DravidianCodeMix sentiment file, keep Roman rows only."""
    df = pd.read_csv(
        path, sep="\t", header=None, names=["label", "text"],
        dtype=str, on_bad_lines="skip",
    )
    before = len(df)
    df = df[~df["label"].isin([not_label])]          # wrong-language rows out
    df = df[df["text"].apply(is_roman)]              # Roman script only
    df = df[df["text"].str.strip().str.len() >= 10]  # too-short rows out
    print(f"  {path}: {before} rows -> {len(df)} usable Roman rows")
    cleaned = df["text"].str.strip().str.replace(r"\s+", " ", regex=True)
    return cleaned.apply(scrub_pii)


def load_english(n):
    """English class: short excerpts from 20 Newsgroups posts."""
    print("  fetching 20 Newsgroups (train split, headers/footers/quotes removed)...")
    news = fetch_20newsgroups(
        subset="train", remove=("headers", "footers", "quotes")
    )
    texts = []
    for doc in news.data:
        # Take the beginning of each post, like a short comment.
        excerpt = scrub_pii(re.sub(r"\s+", " ", doc).strip())[:300]
        if len(excerpt) >= 10 and is_roman(excerpt):
            texts.append(excerpt)
    print(f"  20 Newsgroups: {len(news.data)} posts -> {len(texts)} usable excerpts")
    return pd.Series(texts)


def main():
    print("Loading DravidianCodeMix files...")
    frames = []
    for path, not_label, lang in [
        (f"{RAW}/tamil_sentiment_full.csv", "not-Tamil", "tamil"),
        (f"{RAW}/mal_full_sentiment.tsv", "not-malayalam", "malayalam"),
        (f"{RAW}/kannada_sentiment.csv", "not-Kannada", "kannada"),
    ]:
        texts = load_dravidian(path, not_label)
        frames.append(pd.DataFrame({"text": texts, "language": lang}))

    print("Loading English (20 Newsgroups)...")
    eng = load_english(N_PER_CLASS)
    frames.append(pd.DataFrame({"text": eng, "language": "english"}))

    # Sample exactly N_PER_CLASS per language, then shuffle everything.
    sampled = pd.concat([
        f.sample(n=N_PER_CLASS, random_state=SEED) for f in frames
    ]).sample(frac=1, random_state=SEED).reset_index(drop=True)

    sampled.to_csv("data/dataset.csv", index=False)
    print("\nFinal dataset: data/dataset.csv")
    print(sampled["language"].value_counts().to_string())
    print("Total rows:", len(sampled))


if __name__ == "__main__":
    main()
