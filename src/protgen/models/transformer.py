import torch
import torch.nn as nn

class TransformerModel(nn.Module):
    def __init__(self, nheads=4, layers=4, embedding_dim=128,
                 dim_mlp=256, dropout=0.1, activation_fn='relu'):
        super().__init__()
        self.embedding = nn.Embedding(23, embedding_dim, padding_idx=0)
        self.positional_encoding = nn.Embedding(129, embedding_dim)

        layer = nn.TransformerEncoderLayer(d_model=embedding_dim, nhead=nheads,
            dim_feedforward=dim_mlp, dropout=dropout, activation=activation_fn, batch_first=True)
        self.transformer_enc = nn.TransformerEncoder(encoder_layer=layer, num_layers=layers)
        self.fc_head = nn.Linear(embedding_dim, 23)

        # Family prediction head
        self.family_head = nn.Linear(embedding_dim, 3)

    def encode(self, x): # (B, L)
        L = x.size(1) # during generation x has different lengths
        inp = self.embedding(x) # (B, L, D) 
        pos = self.positional_encoding(torch.arange(L, device=x.device)) # (L, D)
        # broadcasting makes these possible to add together
        h = inp + pos # positional encoding is added across batches (B, L, D)

        # construct upper triangular mask where 1 means ignore
        mask = torch.triu(torch.ones(L, L, dtype=torch.bool), diagonal=1).to(x.device) # (L, L)
        return self.transformer_enc(h, mask=mask) # (B, L, D)

    def forward_generation(self, x): # (B, L)
        encoded = self.encode(x) # (B, L, D)
        logits = self.fc_head(encoded) # (B, L, 23)
        return logits

    def forward_family(self, x): # (B, L)
        encoded = self.encode(x) # (B, L, D)
        family_logits = self.family_head(encoded) # (B, L, 3)
        return family_logits

    def forward(self, x, y=None): # (B, L)
        return self.forward_generation(x)

class TransformerCFG(TransformerModel):
    def __init__(self, nheads=4, layers=4, embedding_dim=128,
                 dim_mlp=256, dropout=0.1, activation_fn='relu', p_drop=0.15):
        super().__init__(nheads, layers, embedding_dim, dim_mlp, dropout, activation_fn)
        self.p_drop = p_drop
        self.null_label = 3 # families are 0, 1, 2 -> index 3 is the null label
        # padding_idx=NULL_LABEL -> null label embedding is a fixed zero vector
        self.label_embedding = nn.Embedding(4, embedding_dim, padding_idx=self.null_label)

    def drop_labels(self, y): # (B)
        # replace each label with the null label with probability p_drop
        drop = torch.rand(y.shape, device=y.device) < self.p_drop
        return torch.where(drop, torch.full_like(y, self.null_label), y)

    def encode(self, x, y): # (B, L), (B)
        L = x.size(1) # during generation x has different lengths
        inp = self.embedding(x) # (B, L, D)
        pos = self.positional_encoding(torch.arange(L, device=x.device)) # (L, D)
        label = self.label_embedding(y).unsqueeze(1) # (B, D) -> (B, 1, D)
        # broadcasting: (B, L, D) + (L, D) + (B, 1, D) -> (B, L, D)
        h = inp + pos + label # label embedding is added to every position

        # construct upper triangular mask where 1 means ignore
        mask = torch.triu(torch.ones(L, L, dtype=torch.bool), diagonal=1).to(x.device) # (L, L)
        return self.transformer_enc(h, mask=mask) # (B, L, D)

    def forward_generation(self, x, y, drop=True): # (B, L), (B)
        # label dropout is on for training AND validation (so val loss also covers the unconditional distribution)
        # cfg_logits turns it off, since it chooses conditional / unconditional explicitly
        if drop:
            y = self.drop_labels(y)
        encoded = self.encode(x, y) # (B, L, D)
        return self.fc_head(encoded) # (B, L, 23)

    def forward(self, x, y): # (B, L), (B)
        return self.forward_generation(x, y)

    @torch.no_grad()
    def cfg_logits(self, x, y, w): # (B, L), (B), float
        # Eq. (12): (1 + w) * log p(x_i | x_<i, y) - w * log p(x_i | x_<i, null)
        y_null = torch.full_like(y, self.null_label)
        logp_cond = self.forward_generation(x, y, drop=False).log_softmax(-1) # (B, L, 23)
        logp_uncond = self.forward_generation(x, y_null, drop=False).log_softmax(-1) # (B, L, 23)
        return (1 + w) * logp_cond - w * logp_uncond




if __name__ == "__main__":
    model = TransformerModel()
    # dummy input and target
    x = torch.randint(0, 23, (32, 129))
    x_shifted = torch.randint(0, 23, (32, 129))

    logits = model(x)
    print(logits.shape)
    logits = logits.reshape(-1, 23)
    x_shifted = x_shifted.reshape(-1)
    print(logits.shape, x_shifted.shape)
    loss = nn.functional.cross_entropy(logits, x_shifted, ignore_index=-1)
    print(loss)

        