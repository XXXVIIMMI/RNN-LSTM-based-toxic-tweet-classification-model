# Central configuration for the Tweet Toxicity project.
# Change these values to tune the model without touching other files.

import os
import torch

# ── Paths ─────────────────────────────────────────────────────
_BASE_DIR        = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH        = os.path.join(_BASE_DIR, "data", "tweets.csv")
CHECKPOINT_DIR   = os.path.join(_BASE_DIR, "src", "checkpoints")
LOG_DIR          = os.path.join(_BASE_DIR, "src", "logs")
VOCAB_PATH       = os.path.join(_BASE_DIR, "src", "checkpoints", "vocab.pkl")

# ── Data ──────────────────────────────────────────────────────
MAX_LEN          = 50          # truncate tweets longer than this
MIN_FREQ         = 1           # minimum token frequency to include in vocab
TEST_SIZE        = 0.2         # 80/20 train/val split
RANDOM_SEED      = 42

# ── Model ─────────────────────────────────────────────────────
EMBED_DIM        = 64
HIDDEN_DIM       = 128
NUM_LAYERS       = 1           # keep low for CPU speed
DROPOUT          = 0.3
BIDIRECTIONAL    = True
NUM_CLASSES      = 2           # 0 = safe, 1 = toxic

# ── Training ──────────────────────────────────────────────────
BATCH_SIZE       = 32
NUM_EPOCHS       = 20
LEARNING_RATE    = 1e-3
CLIP_GRAD_NORM   = 1.0
LR_PATIENCE      = 3           # epochs before reducing LR
LR_FACTOR        = 0.5

# ── Inference ─────────────────────────────────────────────────
THRESHOLD        = 0.5         # toxic probability cutoff

# ── Device ────────────────────────────────────────────────────
DEVICE = torch.device("cpu")   # force CPU — no GPU needed
