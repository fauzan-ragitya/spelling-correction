"""
Spell corrector: the main function the GUI will later call.

For a word x between prev and next, each candidate w gets a score:
    log P(x|w) + log P(w|prev) + log P(next|w)
         error model        language model

It can be also calculated with product of P(x|w) * P(w|prev) * P(next|w), but showing log will be helpful in visualizing a small probability value.

Non-word (x not in vocabulary): candidates are words within max_dist edits, log P(x|w) = -beta * edit distance.
Real-word (x in vocabulary): candidates are words 1 edit away. The typed word keeps probability alpha, the others share (1 - alpha). A word is only flagged if a candidate scores higher than the typed word.

Usage:
checker = make_checker(lm)
errors = check(checker, "some text")

Output:
Each error is a dictionary: text, start, end, kind ("non-word" or "real-word"), suggestions. Each suggestion is a dictionary: word, distance, score.
"""
import math

import nltk_language_model as nlm             # to use another language model, change this
from candidates import confusion_set, generate, make_vocab
from config import ALPHA, BETA
from tokenizer import context, tokenize


def make_checker(lm, max_dist=2, beta=BETA, alpha=ALPHA, top_k=5):    # beta and alpha are set in config.py
    """Bundle the language model, dictionary and settings into one dictionary."""
    vocab = make_vocab(nlm.words(lm))
    return {"lm": lm, "vocab": vocab, "cache": {}, "max_len": max(len(w) for w in vocab),
            "max_dist": max_dist, "beta": beta, "alpha": alpha, "top_k": top_k}


def match_case(original, word):
    if len(original) > 1 and original.isupper():
        return word.upper()
    return word.capitalize() if original[:1].isupper() else word


def check(checker, text):
    """Return a list of errors, in text order."""
    tokens = tokenize(text)
    errors = []
    for i, tok in enumerate(tokens):
        if tok["is_number"]:
            continue
        prev, nxt = context(tokens, i)
        if tok["norm"] not in checker["vocab"]:
            error = non_word_error(checker, tok, prev, nxt)
        else:
            error = real_word_error(checker, tok, prev, nxt)
        if error:
            errors.append(error)
    return errors


def non_word_error(checker, tok, prev, nxt):
    lm, beta = checker["lm"], checker["beta"]
    if len(tok["norm"]) > checker["max_len"] + checker["max_dist"]:
        found = {}       # too long to be within max_dist edits of any dictionary word
    else:
        found = generate(checker["vocab"], tok["norm"], checker["max_dist"], checker["cache"])
    scored = [{"word": c, "distance": d,
               "score": -beta * d + nlm.local_logprob(lm, prev, c, nxt)}
              for c, d in found.items()]
    return make_error(checker, tok, "non-word", scored)


def real_word_error(checker, tok, prev, nxt):
    lm, alpha = checker["lm"], checker["alpha"]
    alternatives = confusion_set(checker["vocab"], tok["norm"], checker["cache"])
    if not alternatives:
        return None
    keep = math.log(alpha) + nlm.local_logprob(lm, prev, tok["norm"], nxt)
    change = math.log((1 - alpha) / len(alternatives))
    scored = [{"word": c, "distance": d, "score": change + nlm.local_logprob(lm, prev, c, nxt)}
              for c, d in alternatives.items()]
    better = [s for s in scored if s["score"] > keep]       # must beat the typed word
    return make_error(checker, tok, "real-word", better) if better else None


def make_error(checker, tok, kind, suggestions):
    suggestions.sort(key=lambda s: (-s["score"], s["word"]))     # best first, ties alphabetical
    top = [{"word": match_case(tok["text"], s["word"]),
            "distance": s["distance"], "score": s["score"]}
           for s in suggestions[:checker["top_k"]]]
    return {"text": tok["text"], "start": tok["start"], "end": tok["end"],
            "kind": kind, "suggestions": top}


if __name__ == "__main__":
    from config import TRAIN_FILE

    lm = nlm.build_lm(nlm.read_sentences(TRAIN_FILE))
    checker = make_checker(lm)
    text = "The compny reported earnngs of 5 mln dlrs, up form a year ago."
    print(check(checker, text))