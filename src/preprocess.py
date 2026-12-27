"""Clean the raw Reuters text and split it into train and test files.

Reuters-specific cleaning happens here (title removal, markup, ticker tags).
Turning text into sentences and words is done by tokenizer.py. The split is by
document, so near-duplicate sentences cannot appear in both sets.

Usage: python src/preprocess.py
"""
import html
import json
import random
import re

from config import (DATA_DIR, MAX_SENT_TOKENS, MIN_SENT_TOKENS, RAW_FILE, SEED,
                    SPLIT_INFO, TEST_FILE, TEST_RATIO, TRAIN_FILE)
from tokenizer import tokenize_sentences

TAG_RE = re.compile(r"<[A-Z0-9.&]{1,12}>")            # <ACME> tickers


def split_title_body(raw: str):
    """First line is the title, the rest is the body."""
    lines = raw.strip().split("\n", 1)
    title = lines[0].strip()
    body = lines[1] if len(lines) > 1 else ""
    return title, body


def strip_markup(text: str) -> str:
    text = html.unescape(text)          # &lt; -> <   &gt; -> >   &amp; -> &
    text = TAG_RE.sub(" ", text)        # remove <TICKER> tags
    return text


def clean_document(raw: str):
    """Raw Reuters text -> list of token lists (one per sentence)."""
    title, body = split_title_body(raw)   # the title is not used in this project
    sentences = tokenize_sentences(strip_markup(body))
    return [s for s in sentences if MIN_SENT_TOKENS <= len(s) <= MAX_SENT_TOKENS]


def main() -> None:
    if not RAW_FILE.exists():
        raise SystemExit(f"{RAW_FILE} not found. Run src/download_corpus.py first.")

    with open(RAW_FILE, encoding="utf-8") as f:
        docs = [json.loads(line) for line in f]

    # split by document
    ids = sorted(d["id"] for d in docs)
    random.Random(SEED).shuffle(ids)
    n_test = round(len(ids) * TEST_RATIO)
    test_ids = set(ids[:n_test])

    counts = {"train": [0, 0], "test": [0, 0]}      # [sentences, tokens]
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with open(TRAIN_FILE, "w", encoding="utf-8") as ftrain, \
         open(TEST_FILE, "w", encoding="utf-8") as ftest:
        for d in docs:
            split = "test" if d["id"] in test_ids else "train"
            out = ftest if split == "test" else ftrain
            for toks in clean_document(d["text"]):
                out.write(" ".join(toks) + "\n")
                counts[split][0] += 1
                counts[split][1] += len(toks)

    info = {
        "seed": SEED,
        "test_ratio": TEST_RATIO,
        "n_documents": len(docs),
        "n_train_docs": len(docs) - n_test,
        "n_test_docs": n_test,
        "train_sentences": counts["train"][0],
        "train_tokens": counts["train"][1],
        "test_sentences": counts["test"][0],
        "test_tokens": counts["test"][1],
        "test_doc_ids": sorted(test_ids),
    }
    with open(SPLIT_INFO, "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)

    print(f"Documents : {len(docs)} (train {info['n_train_docs']} / test {info['n_test_docs']})")
    print(f"Train     : {counts['train'][0]:,} sentences, {counts['train'][1]:,} tokens -> {TRAIN_FILE}")
    print(f"Test      : {counts['test'][0]:,} sentences, {counts['test'][1]:,} tokens -> {TEST_FILE}")


if __name__ == "__main__":
    main()