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
MAX_SAMPLES      = 30000       # 15k toxic + 15k safe (uses full toxic class)
MAX_LEN          = 50          # truncate tweets longer than this
MIN_FREQ         = 2           # minimum token frequency to include in vocab
TEST_SIZE        = 0.2         # 80/20 train/val split
RANDOM_SEED      = 42

# ── Model ─────────────────────────────────────────────────────
EMBED_DIM        = 128
HIDDEN_DIM       = 256
NUM_LAYERS       = 2
DROPOUT          = 0.4
BIDIRECTIONAL    = True
NUM_CLASSES      = 2           # 0 = safe, 1 = toxic

# ── Training ──────────────────────────────────────────────────
BATCH_SIZE       = 64
NUM_EPOCHS       = 30
LEARNING_RATE    = 5e-4
WEIGHT_DECAY     = 1e-4        # L2 regularisation
CLIP_GRAD_NORM   = 1.0
LR_PATIENCE      = 4           # epochs before reducing LR
LR_FACTOR        = 0.5
EARLY_STOP_PATIENCE = 7        # stop if val loss doesn't improve

# ── Inference ─────────────────────────────────────────────────
THRESHOLD        = 0.5         # toxic probability cutoff

# ── Device ────────────────────────────────────────────────────
DEVICE = torch.device("cpu")   # force CPU — no GPU needed
