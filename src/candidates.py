"""Find candidate corrections: vocabulary words within 1 or 2 edits of a word.

Both methods return {candidate: edit distance} and give the same result.
"""
import string

from edit_distance import damerau_levenshtein

ALPHABET = string.ascii_lowercase + "'"


def make_vocab(words):
    """Set of dictionary words, without special tokens such as <num>."""
    return {w for w in words if not w.startswith("<")}


def edits1(word):
    """Every string one edit away (delete, transpose, replace, insert)."""
    splits = [(word[:i], word[i:]) for i in range(len(word) + 1)]
    deletes = {L + R[1:] for L, R in splits if R}
    transposes = {L + R[1] + R[0] + R[2:] for L, R in splits if len(R) > 1}
    replaces = {L + c + R[1:] for L, R in splits if R for c in ALPHABET}
    inserts = {L + c + R for L, R in splits for c in ALPHABET}
    return deletes | transposes | replaces | inserts


def generate(vocab, word, max_dist=2, cache=None):
    """Fast method: edit the word, keep real words, then measure the distance.

    Pass a dictionary as `cache` to remember results between calls.
    """
    if max_dist not in (1, 2):
        raise ValueError("max_dist must be 1 or 2")
    key = (word, max_dist)
    if cache is not None and key in cache:
        return cache[key]

    level1 = edits1(word)
    near = {e for e in level1 if e in vocab}
    if max_dist == 2:
        for e1 in level1:
            near |= {e2 for e2 in edits1(e1) if e2 in vocab}
    distances = {c: damerau_levenshtein(word, c) for c in near - {word}}
    result = {c: d for c, d in distances.items() if d <= max_dist}

    if cache is not None:
        cache[key] = result
    return result


def confusion_set(vocab, word, cache=None):
    """Real words exactly one edit away (for real-word errors)."""
    return generate(vocab, word, max_dist=1, cache=cache)


def brute_force(vocab, word, max_dist=2):
    """Baseline method: compare against every vocabulary word."""
    return {c: d for c in vocab if c != word
            and (d := damerau_levenshtein(word, c)) <= max_dist}


if __name__ == "__main__":
    from config import VOCAB_FILE
    from tokenizer import context, tokenize

    with open(VOCAB_FILE, encoding="utf-8") as f:
        pairs = (line.rstrip("\n").split("\t") for line in f)
        vocab = make_vocab(w for w, c in pairs if int(c) >= 2)

    tokens = tokenize("The compny reported earnngs of 5 mln dlrs, form Reuters.")
    for i, t in enumerate(tokens):
        if t["is_number"]:
            continue
        if t["norm"] not in vocab:
            options = sorted(generate(vocab, t["norm"]).items(), key=lambda x: x[1])[:5]
            print(f"NON-WORD  {t['text']!r:<11} context={context(tokens, i)}  -> {options}")
        else:
            print(f"in vocab  {t['text']!r:<11} confusion set size = {len(confusion_set(vocab, t['norm']))}")