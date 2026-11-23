import torch
from torch import nn

class NGramMLP(nn.Module):
    def __init__(self, vocab_size=23, context=3, emb_dim=32, hidden=256):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim)
        self.net = nn.Sequential(
            nn.Linear(context * emb_dim, hidden),
            nn.BatchNorm1d(hidden),
            nn.Dropout(0.25),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.BatchNorm1d(hidden),
            nn.Dropout(0.25),
            nn.ReLU(),
            nn.Linear(hidden, vocab_size),
        )

    def forward(self, context_tokens):          # (B*L, context)
        e = self.emb(context_tokens)            # (B*L, context, emb_dim)
        e = torch.flatten(e, start_dim=1)       # (B*L, context * emb_dim)
        return self.net(e)       # (B*L, vocab_size) logits
