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
