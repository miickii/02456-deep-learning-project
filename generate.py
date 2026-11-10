import torch
import pandas as pd
from train import DEVICE, train_data
from protgen.models.mlp import NGramMLP
from protgen.models.transformer import TransformerModel

@torch.no_grad()
def mlp_inference(model, context, start_token, max_length, seed=None):
    model.eval()
    if seed is not None:
        torch.manual_seed(seed)
    out = torch.zeros(context, dtype=torch.long, device=DEVICE)
    out[-1] = start_token
    while out[-1] != 2 and len(out) < max_length + context - 1:
        inp = out[-context:].view(1, -1).to(DEVICE)                       
        logits = model(inp).view(-1)
        # set logits for <PAD> and <BOS> to -infinity
        logits[:2] = -torch.inf                            
        next_token = torch.distributions.Categorical(logits=logits).sample().to(DEVICE)
        out = torch.cat((out, next_token.view(1)))
    return out[context - 1:]

@torch.no_grad()
def transformer_inference(model, start_token, max_length, seed=None):
    model.eval()
    if seed is not None:
        torch.manual_seed(seed)
    seq = torch.tensor([start_token], dtype=torch.long, device=DEVICE)
    while seq[-1] != 2 and len(seq) < max_length:
        logits = model(seq.view(1, -1))[0, -1]   # (23,)
        # set logits for <PAD> and <BOS> to -infinity
        logits[:2] = -torch.inf                           
        next_token = torch.distributions.Categorical(logits=logits).sample().to(DEVICE)
        seq = torch.cat((seq, next_token.view(1)))
    return seq


N_SEQ = 20
model_name = "transformer" # ('mlp', 'transformer')
start_token = 1 # <BOS> token

seqs = []

if model_name == "mlp":
    model_path = "results/models/3Gram_mlp.pt"
    model = NGramMLP()
    model.load_state_dict(torch.load(model_path, map_location=DEVICE))
    model.to(DEVICE)

    for _ in range(N_SEQ):
        decoded = train_data.decode(mlp_inference(model=model, context=3, start_token=start_token, max_length=129))
        seqs.append(decoded)

    out_df = pd.DataFrame({"sequence": seqs})
    out_df.to_csv("results/sequences/mlp_sequences.csv", index=False)
    print("Saved generated sequences to: /results/sequences/mlp_sequences.csv")
elif model_name == "transformer":
    model_path = "results/models/Transformer.pt"
    model = TransformerModel()
    model.load_state_dict(torch.load(model_path, map_location=DEVICE))
    model.to(DEVICE)

    for _ in range(N_SEQ):
        decoded = train_data.decode(transformer_inference(model=model, start_token=start_token, max_length=129))
        seqs.append(decoded)

    out_df = pd.DataFrame({"sequence": seqs})
    out_df.to_csv("results/sequences/transformer_sequences.csv", index=False)
    print("Saved generated sequences to: /results/sequences/transformer_sequences.csv")
else:
    print(f"model name {model_name} invalid")