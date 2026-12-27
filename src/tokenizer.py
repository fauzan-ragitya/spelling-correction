"""Split text into words with character positions.

Used both to build the training corpus (preprocess.py) and to read the user's
text, so both are tokenised the same way: lowercase, numbers become <num>,
hyphens split words, stray single letters are dropped.

Each token is a dictionary: text, start, end, norm, sentence, is_number.
"""
import re

from config import NUM_TOKEN

TOKEN_RE = re.compile(r"""
      (?P<acronym>(?:[A-Za-z]\.){2,})             # U.S.
    | (?P<number>\d+(?:[.,/:]\d+)*)               # 15,000  1.5
    | (?P<word>[A-Za-z]+(?:['\u2019][A-Za-z]+)*)  # don't
""", re.VERBOSE)
SENTENCE_END_RE = re.compile(r"[.!?]+(?=\s|$)")

# abbreviations that do not end a sentence
ABBREVIATIONS = {
    "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "mt", "inc", "corp",
    "co", "ltd", "plc", "bros", "vs", "jan", "feb", "mar", "apr", "may",
    "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec", "gen", "gov",
    "col", "ft", "approx", "dept", "est",
}


def tokenize(text):
    tokens, sentence = [], 0
    for m in TOKEN_RE.finditer(text):
        raw, kind = m.group(), m.lastgroup
        if kind == "number":
            norm = NUM_TOKEN
        elif kind == "acronym":
            norm = raw.replace(".", "").lower()
        else:
            norm = raw.replace("\u2019", "'").lower()

        if len(norm) > 1 or norm in ("a", "i"):        # skip stray single letters
            tokens.append({"text": raw,                # as typed
                           "start": m.start(),         # position in the original text
                           "end": m.end(),
                           "norm": norm,               # lowercase form used for lookup
                           "sentence": sentence,
                           "is_number": kind == "number"})

        ends_sentence = (kind != "acronym" and len(norm) > 1 and norm not in ABBREVIATIONS
                         and SENTENCE_END_RE.match(text, m.end()))
        if ends_sentence:
            sentence += 1
    return tokens


def tokenize_sentences(text):
    """Text -> list of sentences, each a list of normalised words."""
    sentences = {}
    for tok in tokenize(text):
        sentences.setdefault(tok["sentence"], []).append(tok["norm"])
    return list(sentences.values())


def context(tokens, i):
    """Words before and after tokens[i] in its sentence ('<s>' / '</s>' at the edges)."""
    tok = tokens[i]
    prev, nxt = "<s>", "</s>"
    if i > 0 and tokens[i - 1]["sentence"] == tok["sentence"]:
        prev = tokens[i - 1]["norm"]
    if i + 1 < len(tokens) and tokens[i + 1]["sentence"] == tok["sentence"]:
        nxt = tokens[i + 1]["norm"]
    return prev, nxt


if __name__ == "__main__":
    toks = tokenize("Shares of Acme Inc. rose 5.2 pct in the U.S. today. Don't sell!")
    for i, t in enumerate(toks):
        print(f"{t['text']:<8} [{t['start']:>2}:{t['end']:<2}] norm={t['norm']:<8} "
              f"sentence={t['sentence']} context={context(toks, i)}")