"""Bigram language model built with nltk.lm (Lidstone smoothing).

The model is a dictionary: {"model": NLTK model, "vocab": vocabulary}.

Usage: python src/nltk_language_model.py   (tunes gamma and evaluates)
"""
import json
import math
import pickle
import time

from nltk.lm import Lidstone
from nltk.lm.preprocessing import pad_both_ends, padded_everygram_pipeline
from nltk.lm.vocabulary import Vocabulary
from nltk.util import bigrams

from config import MODEL_FILE, RESULTS_DIR, TEST_FILE, TRAIN_FILE

START, END, UNK = "<s>", "</s>", "<UNK>"     # NLTK spells the unknown token <UNK>
SPECIAL = {START, END, UNK}


def read_sentences(path):
    with open(path, encoding="utf-8") as f:
        return [line.split() for line in f if line.strip()]


def to_bigrams(sentences):
    """All bigrams of the sentences, padded with <s> and </s>."""
    return [bg for s in sentences for bg in bigrams(pad_both_ends(s, n=2))]


def build_lm(sentences, min_count=2, gamma=0.005):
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


GAMMA_GRID = [1, 0.5, 0.1, 0.05, 0.02, 0.01, 0.005, 0.002, 0.001, 0.0005]


def tune_gamma(lm, dev, grid=GAMMA_GRID):
    ngrams = to_bigrams(dev)
    scores = []
    for g in grid:
        set_gamma(lm, g)
        scores.append((lm["model"].perplexity(ngrams), g))
    return min(scores)[1], scores


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    train_all = read_sentences(TRAIN_FILE)
    test = read_sentences(TEST_FILE)
    MIN_COUNT = 2

    # dev set = last 5% of the training sentences
    cut = int(len(train_all) * 0.95)
    train, dev = train_all[:cut], train_all[cut:]
    print(f"train {len(train):,} | dev {len(dev):,} | test {len(test):,} sentences")

    # A. tune gamma on dev
    t = time.time()
    lm = build_lm(train, min_count=MIN_COUNT)
    print(f"\nFitted NLTK Lidstone in {time.time() - t:.1f}s "
          f"(vocab {len(words(lm)):,} words, min_count={MIN_COUNT})")
    best_gamma, scores = tune_gamma(lm, dev)
    print("\nA. Tuning gamma on the dev set")
    print(f"{'gamma':>8} {'dev perplexity':>16}")
    for ppl, g in sorted(scores, key=lambda x: -x[1]):
        mark = "  <- best" if g == best_gamma else ""
        print(f"{g:>8} {ppl:>16.1f}{mark}")

    # B. final evaluation on test
    final = build_lm(train_all, min_count=MIN_COUNT)
    print("\nB. Test-set perplexity (model retrained on full train)")
    results = {}
    for name, g in [("Laplace (gamma=1)", 1), (f"Lidstone (gamma={best_gamma})", best_gamma)]:
        set_gamma(final, g)
        results[name] = round(perplexity(final, test), 1)
        print(f"  {name:<24}{results[name]:>9.1f}")
    set_gamma(final, best_gamma)

    # C. sanity checks
    print("\nC. Sanity checks")
    total = sum(prob(final, w, "interest") for w in final["vocab"] if w != START)
    print(f"  sum of P(w | 'interest') over the vocabulary = {total:.6f}")
    for prev, w in [("interest", "rates"), ("interest", "bananas"), ("<s>", "the")]:
        print(f"  P({w!r} | {prev!r}) = {prob(final, w, prev):.6f}")
    print("  local score of 'rates' between 'interest' and 'fell':",
          round(local_logprob(final, "interest", "rates", "fell"), 2),
          "vs 'rats':", round(local_logprob(final, "interest", "rats", "fell"), 2))

    with open(RESULTS_DIR / "nltk_lm_results.json", "w") as f:
        json.dump({"min_count": MIN_COUNT, "best_gamma": best_gamma,
                   "dev_perplexity_by_gamma": {str(g): round(p, 1) for p, g in scores},
                   "test_perplexity": results}, f, indent=2)
    print(f"\nSaved {RESULTS_DIR / 'nltk_lm_results.json'}")


if __name__ == "__main__":
    main()