"""Fit the language model on train.txt and save it to data/lm.pkl.

Run this once. The web app loads lm.pkl, so it does not need train.txt.

Usage: python src/build_model.py
"""

import nltk_language_model as nlm
from config import MODEL_FILE, TRAIN_FILE

MIN_COUNT = 2        # words seen fewer than 2 becomes <UNK>
GAMMA = 0.005        # smoothing parameter, tuned in nltk_language_model.py


def main():
    lm = nlm.build_lm(nlm.read_sentences(TRAIN_FILE), min_count=MIN_COUNT, gamma=GAMMA)
    nlm.save_lm(lm)
    print(f"Saved {MODEL_FILE} ({MODEL_FILE.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()