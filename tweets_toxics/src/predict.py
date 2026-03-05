# Inference script — run on the command line or import as a module.
#
# Usage:
#   python predict.py --text "You are absolutely disgusting"
#   python predict.py --file data/test_tweets.txt

import argparse
import torch
import torch.nn.functional as F

import config
from dataset import preprocess_tweet, numericalize, load_vocab, SOS_TOKEN, EOS_TOKEN
from model   import TweetToxicityLSTM


# ── Load model once ───────────────────────────────────────────
def load_model(checkpoint_path: str, vocab: dict) -> TweetToxicityLSTM:
    model = TweetToxicityLSTM(vocab_size=len(vocab)).to(config.DEVICE)
    ckpt  = torch.load(checkpoint_path, map_location=config.DEVICE)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model


# ── Core predict function ─────────────────────────────────────
@torch.no_grad()
def predict(text: str, model: TweetToxicityLSTM, vocab: dict) -> dict:
    """
    Predict toxicity of a single tweet.

    Returns:
        label       : "TOXIC" | "BORDERLINE" | "SAFE"
        toxic_prob  : float  (0-1)
        safe_prob   : float  (0-1)
        tokens      : list of tokens fed to the model
    """
    tokens = preprocess_tweet(text)
    ids    = numericalize(tokens, vocab)
    tensor = torch.tensor(ids, dtype=torch.long).unsqueeze(0).to(config.DEVICE)

    logits     = model(tensor)
    probs      = F.softmax(logits, dim=1)[0]
    toxic_prob = probs[1].item()
    safe_prob  = probs[0].item()

    if toxic_prob >= 0.65:
        label = "TOXIC"
    elif toxic_prob >= 0.35:
        label = "BORDERLINE"
    else:
        label = "SAFE"

    return {
        "label":      label,
        "toxic_prob": round(toxic_prob, 4),
        "safe_prob":  round(safe_prob,  4),
        "tokens":     [SOS_TOKEN] + tokens + [EOS_TOKEN]
    }


def predict_batch(texts: list[str], model, vocab: dict) -> list[dict]:
    return [predict(t, model, vocab) for t in texts]


# ── CLI ───────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Tweet Toxicity Predictor")
    group  = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--text", type=str, help="Single tweet to classify")
    group.add_argument("--file", type=str, help="Path to .txt file (one tweet per line)")
    parser.add_argument(
        "--checkpoint",
        default=f"{config.CHECKPOINT_DIR}/best_model.pt",
        help="Path to model checkpoint"
    )
    args = parser.parse_args()

    vocab = load_vocab(config.VOCAB_PATH)
    model = load_model(args.checkpoint, vocab)

    if args.text:
        result = predict(args.text, model, vocab)
        print(f"\n  Tweet  : {args.text}")
        print(f"  Label  : {result['label']}")
        print(f"  Toxic  : {result['toxic_prob']:.1%}")
        print(f"  Safe   : {result['safe_prob']:.1%}")
        print(f"  Tokens : {result['tokens']}\n")

    elif args.file:
        with open(args.file) as f:
            tweets = [line.strip() for line in f if line.strip()]

        results = predict_batch(tweets, model, vocab)
        print(f"\n{'#':>4}  {'Label':<12}  {'Toxic%':>7}  Tweet")
        print("─" * 70)
        for i, (tweet, r) in enumerate(zip(tweets, results), 1):
            print(f"{i:>4}  {r['label']:<12}  {r['toxic_prob']:>6.1%}  {tweet[:60]}")
        print()


if __name__ == "__main__":
    main()
