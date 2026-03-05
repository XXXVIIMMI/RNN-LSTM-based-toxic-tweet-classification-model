# 🧪 Tweet Toxicity Detector
> Bidirectional LSTM · PyTorch · CPU-friendly

Detects toxic tweets using a full NLP pipeline:
Raw Text → Tokenize → Vocab → Numericalize → Pad → Embedding → BiLSTM → Classify

---

## 📁 Project Structure

```
tweet_toxicity/
├── config.py          ← All hyperparameters & paths
├── dataset.py         ← Tokenization, vocab, Dataset, DataLoader
├── model.py           ← Bidirectional LSTM classifier
├── train.py           ← Training loop with checkpointing
├── predict.py         ← Inference CLI
├── requirements.txt   ← Dependencies
├── data/
│   └── tweets.csv     ← Your dataset (text, label)
├── checkpoints/
│   ├── best_model.pt  ← Saved after training
│   └── vocab.pkl      ← Saved vocabulary
└── logs/
    └── training_log.csv
```

---

## ⚙️ Setup

**Step 1 — Install PyTorch (CPU build):**
```bash
pip install torch==2.2.0+cpu torchvision==0.17.0+cpu torchaudio==2.2.0+cpu \
    --index-url https://download.pytorch.org/whl/cpu
```

**Step 2 — Install other dependencies:**
```bash
pip install -r requirements.txt
```

---

## 🗃️ Dataset Format

Your `data/tweets.csv` must have exactly two columns:

| text | label |
|------|-------|
| I love this! | 0 |
| You are disgusting | 1 |

- `0` = Safe
- `1` = Toxic

A sample dataset is included. For a larger dataset, download the
[Jigsaw Toxic Comment dataset](https://www.kaggle.com/c/jigsaw-toxic-comment-classification-challenge/data) from Kaggle.

---

## 🚀 Training

```bash
python train.py
```

Expected output:
```
[data]  Train: 24  Val: 6  Vocab: 87
[model] Parameters: 98,562

────────────────────────────────────────────────────────────
 Epoch │ Train Loss │ Train Acc │  Val Loss │  Val Acc │    Time
────────────────────────────────────────────────────────────
     1 │     0.6821 │   53.45%  │    0.6754 │  58.33%  │ 0m01s ✓
     2 │     0.6102 │   68.10%  │    0.5934 │  66.67%  │ 0m01s ✓
   ...
    20 │     0.1823 │   94.83%  │    0.2104 │  91.67%  │ 0m01s
────────────────────────────────────────────────────────────
```

---

## 🔍 Inference

**Single tweet:**
```bash
python predict.py --text "You are absolutely disgusting"
```
```
  Tweet  : You are absolutely disgusting
  Label  : TOXIC
  Toxic  : 94.2%
  Safe   : 5.8%
  Tokens : ['<SOS>', 'you', 'are', 'absolutely', 'disgusting', '<EOS>']
```

**Batch from file:**
```bash
python predict.py --file data/test_tweets.txt
```

---

## 🎛️ Tuning (edit config.py)

| Parameter | Default | Notes |
|-----------|---------|-------|
| `MAX_LEN` | 50 | Truncate long tweets |
| `EMBED_DIM` | 64 | Embedding size |
| `HIDDEN_DIM` | 128 | LSTM hidden units |
| `NUM_LAYERS` | 1 | Keep low for CPU |
| `BATCH_SIZE` | 32 | Increase if RAM allows |
| `NUM_EPOCHS` | 20 | More = better (up to a point) |
| `THRESHOLD` | 0.5 | Toxic probability cutoff |

---

## ⏱️ CPU Training Time

| Dataset Size | Time / Epoch |
|---|---|
| 1,000 tweets | ~5 sec |
| 10,000 tweets | ~45 sec |
| 100,000 tweets | ~7 min |
