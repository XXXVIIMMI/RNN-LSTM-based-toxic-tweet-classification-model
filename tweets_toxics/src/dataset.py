# ── dataset.py ───────────────────────────────────────────────
# Handles tokenization, vocabulary building, numericalization,
# padding, and the PyTorch Dataset / DataLoader setup.
#
# Supports two CSV formats:
#   1. Custom format  →  columns: text | label  (0=safe, 1=toxic)
#   2. Jigsaw format  →  columns: comment_text | toxic  (+ other cols)

import re
import pickle
from collections import Counter

import torch
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence
import pandas as pd
from sklearn.model_selection import train_test_split

import config

# ── Special tokens ────────────────────────────────────────────
PAD_TOKEN = "<PAD>"   # index 0
UNK_TOKEN = "<UNK>"   # index 1
SOS_TOKEN = "<SOS>"   # index 2
EOS_TOKEN = "<EOS>"   # index 3
SPECIAL_TOKENS = [PAD_TOKEN, UNK_TOKEN, SOS_TOKEN, EOS_TOKEN]


# ── 1. Preprocessing ──────────────────────────────────────────
def preprocess_tweet(text: str) -> list[str]:
    """
    Clean and tokenize a raw tweet string.
    Returns a list of lowercase tokens.
    """
    text = str(text).lower()
    text = re.sub(r"http\S+|www\.\S+", "<url>",  text)   # URLs
    text = re.sub(r"@\w+",             "<user>",  text)   # @mentions
    text = re.sub(r"#",                "",        text)   # strip # from hashtags
    text = re.sub(r"[^\w\s<>]",        "",        text)   # remove punctuation
    text = re.sub(r"\s+",              " ",       text).strip()
    tokens = text.split()
    return tokens[:config.MAX_LEN]                        # truncate


# ── 2. Vocabulary ─────────────────────────────────────────────
def build_vocab(tokenized_texts: list[list[str]]) -> dict:
    """
    Build a word → index vocabulary from a list of tokenized sentences.
    Special tokens occupy indices 0-3.
    """
    all_tokens = [t for tokens in tokenized_texts for t in tokens]
    counter    = Counter(all_tokens)

    vocab = {tok: i for i, tok in enumerate(SPECIAL_TOKENS)}  # 0-3

    offset = len(SPECIAL_TOKENS)
    for i, (token, freq) in enumerate(counter.most_common()):
        if freq >= config.MIN_FREQ:
            vocab[token] = i + offset

    return vocab


def save_vocab(vocab: dict, path: str = config.VOCAB_PATH):
    with open(path, "wb") as f:
        pickle.dump(vocab, f)
    print(f"[vocab] Saved {len(vocab)} tokens → {path}")


def load_vocab(path: str = config.VOCAB_PATH) -> dict:
    with open(path, "rb") as f:
        return pickle.load(f)


# ── 3. Numericalization ───────────────────────────────────────
def numericalize(tokens: list[str], vocab: dict) -> list[int]:
    """Convert token list to integer IDs, wrapped with SOS/EOS."""
    ids  = [vocab[SOS_TOKEN]]
    ids += [vocab.get(t, vocab[UNK_TOKEN]) for t in tokens]
    ids += [vocab[EOS_TOKEN]]
    return ids


# ── 4. Dataset class ──────────────────────────────────────────
class TweetDataset(Dataset):
    def __init__(self, texts: list[str], labels: list[int], vocab: dict):
        self.labels    = labels
        self.sequences = []

        for text in texts:
            tokens = preprocess_tweet(text)
            ids    = numericalize(tokens, vocab)
            self.sequences.append(torch.tensor(ids, dtype=torch.long))

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        return self.sequences[idx], self.labels[idx]


# ── 5. Collate (padding) ──────────────────────────────────────
def collate_fn(batch):
    """Pad variable-length sequences to the same length in a batch."""
    seqs, labels = zip(*batch)
    padded = pad_sequence(seqs, batch_first=True, padding_value=0)  # PAD=0
    return padded, torch.tensor(labels, dtype=torch.long)


# ── 6. Detect CSV format ──────────────────────────────────────
def load_dataframe(data_path: str) -> pd.DataFrame:
    """
    Auto-detect whether the CSV is custom format or Jigsaw format
    and return a unified DataFrame with columns: text | label

    Custom format:  text, label
    Jigsaw format:  comment_text, toxic (+ severe_toxic, obscene, etc.)
    """
    df = pd.read_csv(data_path)

    # ── Jigsaw format ─────────────────────────────────────────
    if "comment_text" in df.columns and "toxic" in df.columns:
        print("[data] Detected Jigsaw format")
        df = df[["comment_text", "toxic"]].copy()
        df = df.rename(columns={"comment_text": "text", "toxic": "label"})

        # Subsample to keep training fast on CPU
        # Increase config.MAX_SAMPLES for better accuracy
        if len(df) > config.MAX_SAMPLES:
            toxic = df[df["label"] == 1].sample(
                        min(config.MAX_SAMPLES // 2, (df["label"] == 1).sum()),
                        random_state=config.RANDOM_SEED)
            safe  = df[df["label"] == 0].sample(
                        min(config.MAX_SAMPLES // 2, (df["label"] == 0).sum()),
                        random_state=config.RANDOM_SEED)
            df = pd.concat([toxic, safe]).sample(
                        frac=1, random_state=config.RANDOM_SEED).reset_index(drop=True)
            print(f"[data] Subsampled to {len(df)} rows (balanced)")

    # ── Custom format ─────────────────────────────────────────
    elif "text" in df.columns and "label" in df.columns:
        print("[data] Detected custom format")
        df = df[["text", "label"]].copy()

    else:
        raise ValueError(
            "CSV must have either:\n"
            "  Custom format: 'text' and 'label' columns\n"
            "  Jigsaw format: 'comment_text' and 'toxic' columns"
        )

    df = df.dropna(subset=["text", "label"])
    df["label"] = df["label"].astype(int)
    return df


# ── 7. Build DataLoaders ──────────────────────────────────────
def get_dataloaders(data_path: str = config.DATA_PATH):
    """
    Load CSV, split into train/val, build vocab, return DataLoaders.
    Works with both custom and Jigsaw CSV formats automatically.
    """
    df     = load_dataframe(data_path)
    texts  = df["text"].tolist()
    labels = df["label"].tolist()

    # Class distribution info
    n_toxic = sum(labels)
    n_safe  = len(labels) - n_toxic
    print(f"[data] Total: {len(df)}  Toxic: {n_toxic}  Safe: {n_safe}")

    # Train / val split
    tr_texts, val_texts, tr_labels, val_labels = train_test_split(
        texts, labels,
        test_size    = config.TEST_SIZE,
        random_state = config.RANDOM_SEED,
        stratify     = labels
    )

    # Build vocab from training data only (prevent data leakage)
    tokenized_train = [preprocess_tweet(t) for t in tr_texts]
    vocab = build_vocab(tokenized_train)
    save_vocab(vocab)

    train_ds = TweetDataset(tr_texts,  tr_labels,  vocab)
    val_ds   = TweetDataset(val_texts, val_labels, vocab)

    train_loader = DataLoader(
        train_ds,
        batch_size  = config.BATCH_SIZE,
        shuffle     = True,
        collate_fn  = collate_fn,
        num_workers = 0          # safe for CPU
    )
    val_loader = DataLoader(
        val_ds,
        batch_size  = config.BATCH_SIZE,
        shuffle     = False,
        collate_fn  = collate_fn,
        num_workers = 0
    )

    print(f"[data] Train: {len(train_ds)}  Val: {len(val_ds)}  Vocab: {len(vocab)}")
    return train_loader, val_loader, vocab