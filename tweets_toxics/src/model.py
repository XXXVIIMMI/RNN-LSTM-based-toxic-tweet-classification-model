# Bidirectional LSTM classifier for tweet toxicity detection.

import torch
import torch.nn as nn
import config


class TweetToxicityLSTM(nn.Module):
    """
    Architecture:
        Input IDs
          → Embedding (vocab_size × embed_dim)
          → Dropout
          → Bidirectional LSTM  (num_layers)
          → Concat last fwd + bwd hidden states
          → Dropout
          → Linear  (hidden_dim*2 → num_classes)
          → [Softmax applied externally via CrossEntropyLoss / F.softmax]
    """

    def __init__(
        self,
        vocab_size: int,
        embed_dim:  int  = config.EMBED_DIM,
        hidden_dim: int  = config.HIDDEN_DIM,
        num_layers: int  = config.NUM_LAYERS,
        num_classes:int  = config.NUM_CLASSES,
        dropout:    float= config.DROPOUT,
        bidirectional: bool = config.BIDIRECTIONAL,
        pad_idx:    int  = 0,
    ):
        super().__init__()

        self.hidden_dim    = hidden_dim
        self.num_layers    = num_layers
        self.bidirectional = bidirectional
        self.num_directions = 2 if bidirectional else 1

        # 1 ── Embedding layer
        self.embedding = nn.Embedding(
            vocab_size, embed_dim,
            padding_idx=pad_idx   # PAD tokens → zero gradient
        )

        # 2 ── Bidirectional LSTM
        self.lstm = nn.LSTM(
            input_size   = embed_dim,
            hidden_size  = hidden_dim,
            num_layers   = num_layers,
            batch_first  = True,
            bidirectional= bidirectional,
            dropout      = dropout if num_layers > 1 else 0.0
        )

        # 3 ── Classifier head
        self.dropout = nn.Dropout(dropout)
        self.fc      = nn.Linear(hidden_dim * self.num_directions, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x : (batch, seq_len)  — padded integer token IDs
        returns logits : (batch, num_classes)
        """
        # Embedding
        embedded = self.dropout(self.embedding(x))

        # LSTM
        _, (hidden, _) = self.lstm(embedded)
      

        if self.bidirectional:
            # Concatenate last forward & backward hidden states
            hidden = torch.cat([hidden[-2], hidden[-1]], dim=1)
        else:
            hidden = hidden[-1]
        # hidden : (batch, hidden_dim * num_directions)

        out = self.fc(self.dropout(hidden))
        # out : (batch, num_classes)
        return out

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
