"""
Fit the language model on train.txt and save it to data/lm.pkl.

"""

import nltk_language_model as nlm
from config import GAMMA, MIN_COUNT, MODEL_FILE, TRAIN_FILE


def main():
    lm = nlm.build_lm(nlm.read_sentences(TRAIN_FILE), min_count=MIN_COUNT, gamma=GAMMA)
    nlm.save_lm(lm)
    print(f"Saved {MODEL_FILE} ({MODEL_FILE.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()