import torch
import pandas as pd
from train import DEVICE, train_data
from protgen.models.mlp import NGramMLP

AA = "ACDEFGHIKLMNPQRSTVWY"

start_tokens = list(AA)

@torch.no_grad()
def mlp_inference(model, context, start_token, max_length, seed=None):
    model.eval()
    if seed is not None:
        torch.manual_seed(seed)
    out = torch.zeros(context, dtype=torch.long, device=DEVICE)
    out[-1] = start_token
    while out[-1] != 2 and len(out) < max_length + context - 1:
        inp = out[-context:].view(1, -1)                       
        logits = model(inp).view(-1)                           
        next_token = torch.distributions.Categorical(logits=logits).sample()
        out = torch.cat((out, next_token.view(1)))
    return out[context - 1:]

model_path = "results/models/3Gram_mlp.pt"
model = NGramMLP()
model.load_state_dict(torch.load(model_path, map_location=DEVICE))

seqs = []
for start_token in start_tokens:
    start_token = train_data.encode(start_token)[1]
    decoded = train_data.decode(mlp_inference(model=model, context=3, start_token=start_token, max_length=129))
    seqs.append(decoded)

out_df = pd.DataFrame({"sequence": seqs})

out_df.to_csv("results/sequences/generated_seqeuences.csv", index=False)