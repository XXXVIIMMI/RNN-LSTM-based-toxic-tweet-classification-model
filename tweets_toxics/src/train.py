
# Full training loop with validation, checkpointing, and logging.
# Run: python train.py

import os
import time
import pickle

import torch
import torch.nn as nn
import torch.optim as optim

import config
from dataset import get_dataloaders
from model   import TweetToxicityLSTM


# ── Helpers ───────────────────────────────────────────────────
def epoch_time(start: float, end: float):
    elapsed = end - start
    return int(elapsed // 60), int(elapsed % 60)


def train_one_epoch(model, loader, optimizer, criterion):
    model.train()
    total_loss, correct, total = 0.0, 0, 0

    for sequences, labels in loader:
        sequences = sequences.to(config.DEVICE)
        labels    = labels.to(config.DEVICE)

        optimizer.zero_grad()
        logits = model(sequences)                          
        loss   = criterion(logits, labels)                
        loss.backward()                                    

        nn.utils.clip_grad_norm_(                          
            model.parameters(), config.CLIP_GRAD_NORM
        )

        optimizer.step()

        total_loss += loss.item()
        preds       = logits.argmax(dim=1)
        correct    += (preds == labels).sum().item()
        total      += labels.size(0)

    return total_loss / len(loader), correct / total


@torch.no_grad()
def evaluate(model, loader, criterion):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0

    for sequences, labels in loader:
        sequences = sequences.to(config.DEVICE)
        labels    = labels.to(config.DEVICE)

        logits = model(sequences)
        loss   = criterion(logits, labels)

        total_loss += loss.item()
        preds       = logits.argmax(dim=1)
        correct    += (preds == labels).sum().item()
        total      += labels.size(0)

    return total_loss / len(loader), correct / total


# ── Main ──────────────────────────────────────────────────────
def main():
    os.makedirs(config.CHECKPOINT_DIR, exist_ok=True)
    os.makedirs(config.LOG_DIR,        exist_ok=True)

    # 1. Data
    train_loader, val_loader, vocab = get_dataloaders(config.DATA_PATH)

    # 2. Model
    model = TweetToxicityLSTM(vocab_size=len(vocab)).to(config.DEVICE)
    print(f"[model] Parameters: {model.count_parameters():,}")

    # 3. Optimizer & scheduler
    optimizer = optim.Adam(
        model.parameters(),
        lr=config.LEARNING_RATE,
        weight_decay=config.WEIGHT_DECAY,   # L2 regularisation
    )
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        patience=config.LR_PATIENCE,
        factor  =config.LR_FACTOR,
    )
    criterion = nn.CrossEntropyLoss()

    # 4. Training loop
    best_val_loss = float("inf")
    epochs_no_improve = 0
    log_rows = []

    print("\n" + "─" * 60)
    print(f"{'Epoch':>6} │ {'Train Loss':>10} │ {'Train Acc':>9} │ "
          f"{'Val Loss':>9} │ {'Val Acc':>8} │ {'Time':>7}")
    print("─" * 60)

    for epoch in range(1, config.NUM_EPOCHS + 1):
        t0 = time.time()

        tr_loss, tr_acc  = train_one_epoch(model, train_loader, optimizer, criterion)
        val_loss, val_acc = evaluate(model, val_loader, criterion)

        scheduler.step(val_loss)

        mins, secs = epoch_time(t0, time.time())

        marker = " ✓" if val_loss < best_val_loss else ""
        print(f"{epoch:>6} │ {tr_loss:>10.4f} │ {tr_acc:>8.2%} │ "
              f"{val_loss:>9.4f} │ {val_acc:>7.2%} │ {mins}m{secs:02d}s{marker}")

        # Save best checkpoint / early stopping
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            epochs_no_improve = 0
            torch.save(
                {"epoch": epoch, "model_state": model.state_dict(),
                 "val_loss": val_loss, "val_acc": val_acc},
                os.path.join(config.CHECKPOINT_DIR, "best_model.pt")
            )
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= config.EARLY_STOP_PATIENCE:
                print(f"\n[train] Early stopping at epoch {epoch} "
                      f"(no improvement for {config.EARLY_STOP_PATIENCE} epochs)")
                log_rows.append({
                    "epoch": epoch, "train_loss": tr_loss, "train_acc": tr_acc,
                    "val_loss": val_loss, "val_acc": val_acc
                })
                break

        log_rows.append({
            "epoch": epoch, "train_loss": tr_loss, "train_acc": tr_acc,
            "val_loss": val_loss, "val_acc": val_acc
        })

    print("─" * 60)
    print(f"[train] Done. Best val loss: {best_val_loss:.4f}")
    print(f"[train] Checkpoint saved → {config.CHECKPOINT_DIR}/best_model.pt")

    # Save training log
    import csv
    log_path = os.path.join(config.LOG_DIR, "training_log.csv")
    with open(log_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=log_rows[0].keys())
        writer.writeheader()
        writer.writerows(log_rows)
    print(f"[train] Log saved → {log_path}")


if __name__ == "__main__":
    main()
