"""
romanlipi — predict.py
======================
Use the trained model to identify the language of a sentence typed
in Roman (English) letters.

Usage:
    python predict.py "nange oota beku"
    python predict.py "sapadu ready ah" "how are you doing today"
    python predict.py                # interactive: type sentences, Ctrl+C to quit

Output: the predicted language plus the model's confidence for each
of the four languages, so you can see when it is unsure (e.g. a
code-mixed sentence splits its confidence across two languages).
"""

import sys

import joblib

MODEL_PATH = "model.joblib"
LANGUAGES = ["english", "kannada", "malayalam", "tamil"]


def load_model():
    try:
        return joblib.load(MODEL_PATH)
    except FileNotFoundError:
        print(f"Model not found: {MODEL_PATH}")
        print("Train it first:  python train.py")
        sys.exit(1)


def predict(model, text):
    """Return (predicted language, {language: probability})."""
    probs = model.predict_proba([text])[0]
    # predict_proba columns follow the classifier's class order.
    order = list(model.classes_)
    scores = {lang: float(probs[order.index(lang)]) for lang in LANGUAGES}
    best = max(scores, key=scores.get)
    return best, scores


def show(text, best, scores):
    print(f'\n"{text}"')
    print(f"  -> {best.upper()}  (confidence {scores[best]:.0%})")
    detail = "  ".join(f"{lang}: {scores[lang]:.0%}" for lang in LANGUAGES)
    print(f"     {detail}")


def main():
    model = load_model()
    sentences = sys.argv[1:]
    if sentences:
        for text in sentences:
            best, scores = predict(model, text)
            show(text, best, scores)
        return

    print("romanlipi — type a sentence in Roman letters (Ctrl+C to quit)")
    try:
        while True:
            text = input("\n> ").strip()
            if not text:
                continue
            best, scores = predict(model, text)
            show(text, best, scores)
    except (KeyboardInterrupt, EOFError):
        print("\nBye!")


if __name__ == "__main__":
    main()
