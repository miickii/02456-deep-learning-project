import torch
from torch import nn

# MLP
class mlp (nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()
        
        self.embedding = nn.Embedding(num_embeddings=23, embedding_dim=16)
        
        self.net = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, output_size)
        )

    def forward(self, x):
        x = self.embedding(x)
        x = torch.flatten(x, start_dim=1)
        return self.net(x)


from protgen.data import ProteinDataset, IGNORE_INDEX
import torch.nn.functional as F
import numpy as np

class MLP(nn.Module):
    def __init__(self, vocab_size=23, hidden_size=128):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(3 * vocab_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, vocab_size),
        )

    def forward(self, features):
        return self.net(features)


def one_hot_encode(idx, vocab_size):
    one_hot = np.zeros(vocab_size, dtype=np.float32)
    one_hot[idx] = 1.0
    return one_hot

def one_hot_encode_sequence(sequence, vocab_size):
    encoding = np.array([one_hot_encode(idx, vocab_size) for idx in sequence], dtype=np.float32)
    return encoding

def generate_subsequences(x, x_shifted):
    sequences = []
    targets = []
    for i in range(3, x.shape[1]):
        sequences.append(x[:, i-3:i])
        targets.append(x_shifted[:, i-1])

    sequences = torch.stack(sequences, dim=1)
    # print(sequences.shape, sequences[0].shape)

    encoded = []
    for protein in sequences:
        for subsequence in protein:
            encoded.append(one_hot_encode_sequence(subsequence.numpy(), vocab_size=train_data.vocab_size))

    encoded = torch.from_numpy(np.stack(encoded))
    targets = torch.stack(targets, dim=1).reshape(-1)
    return encoded.flatten(start_dim=1), targets

def train(model, num_epochs, train_loader, optimizer, device):
    for epoch in range(num_epochs):
        model.train()

        total_loss = 0.0
        total_targets = 0
        for x, x_shifted, y, length in train_loader:
            features, targets = generate_subsequences(x, x_shifted)
            features, targets = features.to(device), targets.to(device)

            logits = model(features)
            loss = F.cross_entropy(logits, targets, ignore_index=IGNORE_INDEX)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            n_targets = (targets != -1).sum().item()
            total_loss += loss.item() * n_targets
            total_targets += n_targets

        train_loss = total_loss / total_targets
        print(f"Epoch {epoch + 1}: train loss = {train_loss:.4f}")

if __name__ == "__main__":
    from torch.utils.data import DataLoader
    train_data = ProteinDataset(path_to_data="data/train.csv")
    # DataLoader
    train_loader = DataLoader(train_data, batch_size=32, shuffle=True)

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = MLP(vocab_size=train_data.vocab_size, hidden_size=128).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    num_epochs = 10
    train(model, num_epochs, train_loader, optimizer, device=device)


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
