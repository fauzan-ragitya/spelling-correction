"""Flask web app: serves the page and checks the text sent from it.

Run locally:  python app.py   then open http://127.0.0.1:5000
Before that, create the model once:  python src/build_model.py
"""
import sys
from pathlib import Path

from flask import Flask, jsonify, request

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))          # so the src/ modules can be imported

import nltk_language_model as nlm              # noqa: E402
from config import MODEL_FILE, VOCAB_FILE      # noqa: E402
from corrector import check, make_checker      # noqa: E402

MAX_CHARS = 500
PAGE_SIZE = 100          # words per page in the word list

if not MODEL_FILE.exists():
    raise RuntimeError(f"{MODEL_FILE} not found. Run: python src/build_model.py")
if not VOCAB_FILE.exists():
    raise RuntimeError(f"{VOCAB_FILE} not found. Run: python src/generate_stats.py")

app = Flask(__name__)
checker = make_checker(nlm.load_lm(MODEL_FILE))      # loaded once when the app starts


MIN_COUNT = 2        # same cutoff as build_model.py: rarer words are not in the dictionary


def load_words():
    """Dictionary words with their counts, already in alphabetical order."""
    with open(VOCAB_FILE, encoding="utf-8") as f:
        pairs = [(w, int(c)) for w, c in (line.rstrip("\n").split("\t") for line in f)]
    return [(w, c) for w, c in pairs if c >= MIN_COUNT]


WORDS = load_words()


def utf16_length(text):
    """Length as JavaScript counts it (emoji count as 2)."""
    return len(text.encode("utf-16-le")) // 2


@app.route("/")
def home():
    return (ROOT / "public" / "index.html").read_text(encoding="utf-8")


@app.route("/check", methods=["POST"])
def check_text():
    data = request.get_json(silent=True) or {}
    text = data.get("text", "")
    if not isinstance(text, str) or not text.strip():
        return jsonify(error="Please enter some text."), 400
    if len(text) > MAX_CHARS:
        return jsonify(error=f"Text is limited to {MAX_CHARS} characters."), 400

    errors = check(checker, text)
    for e in errors:          # the page highlights by position, so use JavaScript positions
        e["start"] = utf16_length(text[:e["start"]])
        e["end"] = utf16_length(text[:e["end"]])
    return jsonify(errors=errors)


@app.route("/words")
def word_list():
    """One page of the word list, optionally only the words containing ?q=..."""
    query = request.args.get("q", "").strip().lower()[:50]
    matches = [item for item in WORDS if query in item[0]] if query else WORDS
    pages = max(1, -(-len(matches) // PAGE_SIZE))                 # round up
    page = min(max(request.args.get("page", 1, type=int), 1), pages)
    start = (page - 1) * PAGE_SIZE
    return jsonify(total=len(matches), page=page, pages=pages,
                   words=matches[start:start + PAGE_SIZE])


if __name__ == "__main__":
    app.run(debug=True)
