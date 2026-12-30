"""Paths and settings shared by all scripts."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# folders
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "corpus_raw"
RESULTS_DIR = ROOT / "results"

# files
RAW_FILE = RAW_DIR / "reuters_raw.jsonl"      # raw documents
TRAIN_FILE = DATA_DIR / "train.txt"           # cleaned sentences
TEST_FILE = DATA_DIR / "test.txt"             # cleaned sentences
SPLIT_INFO = DATA_DIR / "split_info.json"     # which documents are in the test set
MODEL_FILE = DATA_DIR / "lm.pkl"                # fitted language model used by the app
VOCAB_FILE = DATA_DIR / "vocab_train.tsv"     # word and count

# settings
SEED = 42              # for a reproducible split
TEST_RATIO = 0.10      # 90/10 split
NUM_TOKEN = "<num>"    # replaces every number
MIN_SENT_TOKENS = 3    # drop shorter sentences
MAX_SENT_TOKENS = 80   # drop longer sentences (data tables)

# tuned settings (chosen by evaluate.py; copy its "Chosen" line here)
MIN_COUNT = 2          # words seen fewer times become <UNK> and are not in the dictionary
GAMMA = 0.005          # Lidstone smoothing: how much probability unseen bigrams get
BETA = 7.0             # penalty per edit for a non-word (larger = trust the typed letters more)
ALPHA = 0.99           # probability that a typed real word is correct (larger = flag fewer words)
