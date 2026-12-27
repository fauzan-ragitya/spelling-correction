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