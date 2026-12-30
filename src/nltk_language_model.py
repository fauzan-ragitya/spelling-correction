"""Bigram language model built with nltk.lm (Lidstone smoothing).

The model is a dictionary: {"model": NLTK model, "vocab": vocabulary}.

Usage: python src/nltk_language_model.py   (quick sanity check; gamma is tuned in evaluate.py)
"""
import math
import pickle

from nltk.lm import Lidstone
from nltk.lm.preprocessing import pad_both_ends, padded_everygram_pipeline
from nltk.lm.vocabulary import Vocabulary
from nltk.util import bigrams

from config import GAMMA, MIN_COUNT, MODEL_FILE, TRAIN_FILE

START, END, UNK = "<s>", "</s>", "<UNK>"     # NLTK spells the unknown token <UNK>
SPECIAL = {START, END, UNK}


def read_sentences(path):
    with open(path, encoding="utf-8") as f:
        return [line.split() for line in f if line.strip()]


def to_bigrams(sentences):
    """All bigrams of the sentences, padded with <s> and </s>."""
    return [bg for s in sentences for bg in bigrams(pad_both_ends(s, n=2))]


def build_lm(sentences, min_count=MIN_COUNT, gamma=GAMMA):
    """Fit the model. Returns a dictionary holding the NLTK model and its vocabulary."""
    # build the vocabulary from padded text so <s> and </s> are known words
    padded_words = (w for s in sentences for w in pad_both_ends(s, n=2))
    vocab = Vocabulary(padded_words, unk_cutoff=min_count)

    model = Lidstone(gamma, 2, vocabulary=vocab)
    train_ngrams, _ = padded_everygram_pipeline(2, sentences)
    model.fit(train_ngrams)
    return {"model": model, "vocab": vocab}


def save_lm(lm, path=MODEL_FILE):
    with open(path, "wb") as f:
        pickle.dump(lm, f)


def load_lm(path=MODEL_FILE):
    with open(path, "rb") as f:
        return pickle.load(f)


def set_gamma(lm, gamma):
    """Change gamma without refitting."""
    lm["model"].gamma = gamma


def in_vocab(lm, word):
    """True for normal words the model knows."""
    return word in lm["vocab"] and word not in SPECIAL


def words(lm):
    """All normal vocabulary words (the dictionary)."""
    return [w for w in lm["vocab"] if w not in SPECIAL]


def prob(lm, word, prev=START):
    """P(word | prev). Unknown words become <UNK>."""
    return lm["model"].score(word, [prev])


def logprob(lm, word, prev=START):
    """Natural log of P(word | prev)."""
    return math.log(prob(lm, word, prev))


def sentence_logprob(lm, tokens):
    seq = [START] + list(tokens) + [END]
    return sum(logprob(lm, w, p) for p, w in zip(seq, seq[1:]))


def local_logprob(lm, prev, word, next_word=None):
    """Score one word in context: log P(word | prev) + log P(next_word | word)."""
    score = logprob(lm, word, prev)
    if next_word is not None:
        score += logprob(lm, next_word, word)
    return score


def perplexity(lm, sentences):
    return lm["model"].perplexity(to_bigrams(sentences))


def main():
    """Quick check: the probabilities of the words after 'interest' add up to 1."""
    lm = build_lm(read_sentences(TRAIN_FILE))
    print(f"vocabulary: {len(words(lm)):,} words")
    total = sum(prob(lm, w, "interest") for w in lm["vocab"] if w != START)
    print(f"sum of P(w | 'interest') over the vocabulary = {total:.6f}")
    print(f"P('rates' | 'interest') = {prob(lm, 'rates', 'interest'):.6f}")
    print(f"P('bananas' | 'interest') = {prob(lm, 'bananas', 'interest'):.6f}")


if __name__ == "__main__":
    main()
