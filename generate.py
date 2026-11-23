import torch
import pandas as pd
from train import DEVICE, train_data
from protgen.models.mlp import NGramMLP
from protgen.models.transformer import TransformerModel, TransformerCFG
import os

@torch.no_grad()
def mlp_inference(model, context, start_token, max_length):
    model.eval()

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
def transformer_inference(model, start_token, max_length):
    model.eval()

    seq = torch.tensor([start_token], dtype=torch.long, device=DEVICE)
    while seq[-1] != 2 and len(seq) < max_length:
        logits = model(seq.view(1, -1))[0, -1]   # (23,)
        # set logits for <PAD> and <BOS> to -infinity
        logits[:2] = -torch.inf                           
        next_token = torch.distributions.Categorical(logits=logits).sample().to(DEVICE)
        seq = torch.cat((seq, next_token.view(1)))
    return seq

@torch.no_grad()
def guided_transformer_inference(model, start_token, target_family, guidance_strength=1.0, max_length=129):
    model.eval()
    device = next(model.parameters()).device

    EOS_TOKEN = 2
    amino_acids = torch.arange(3, 23, device=device)
    seq = torch.tensor([start_token], dtype=torch.long, device=DEVICE)
    while seq[-1] != 2 and len(seq) < max_length:
        hidden = model.encode(seq.view(1, -1)) # (1, L, D)

        # Generators next token logits
        logits = model.fc_head(hidden)[0, -1] # (23,)
        logits[:2] = -torch.inf # Block PAD and BOS

        # Dont allow EOS token if sequence is only 1 long
        if len(seq) == 1:
            logits[EOS_TOKEN] = -torch.inf

        scores = torch.log_softmax(logits, dim=-1)

        if guidance_strength > 0:
            prefixes = seq.unsqueeze(0).expand(20, -1) # (20, L)
            candidates = torch.cat([prefixes, amino_acids[:, None]], dim=1) # (20, L+1)

            # classify each candidate sequence
            family_logits = model.forward_family(candidates)[:, -1, :]
            family_log_probs = torch.log_softmax(family_logits, dim=-1) # (20, 3)

            scores[amino_acids] += guidance_strength * family_log_probs[:, target_family]

            if len(seq) > 1:
                current_family_logits = model.family_head(hidden)[0, -1] # (3,) select last token for classification
                current_family_log_probs = torch.log_softmax(current_family_logits, dim=-1)
                scores[EOS_TOKEN] += guidance_strength * current_family_log_probs[target_family]

        next_token = torch.distributions.Categorical(logits=scores).sample()
        seq = torch.cat((seq, next_token.view(1)))
            
    return seq

@torch.no_grad()
def cfg_transformer_inference(model, start_token, target_family, guidance_strength=1.0, max_length=129):
    w = guidance_strength - 1 # lambda = 1 + w
    model.eval()
    device = next(model.parameters()).device

    EOS_TOKEN = 2
    y = torch.tensor([target_family], dtype=torch.long, device=device) # (B,) = (1,)
    seq = torch.tensor([start_token], dtype=torch.long, device=device)
    while seq[-1] != EOS_TOKEN and len(seq) < max_length:
        logits = model.cfg_logits(seq.view(1, -1), y, w)[0, -1] # (1, L, 23) -> (23,) last position

        logits[:2] = -torch.inf # Block PAD and BOS

        # Dont allow EOS token if sequence is only 1 long
        if len(seq) == 1:
            logits[EOS_TOKEN] = -torch.inf

        next_token = torch.distributions.Categorical(logits=logits).sample()
        seq = torch.cat((seq, next_token.view(1)))
            
    return seq


N_SEQ = 500
model_name = "guided_transformer" # ('mlp', 'transformer', 'guided_transformer', 'cfg_transformer')
guidance_strength = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0] # lambda
target_family = [0, 1, 2]
start_token = 1 # <BOS> token
seed = 42
if seed is not None:
    torch.manual_seed(seed)

if model_name == "mlp":
    model_path = "results/models/3Gram_mlp.pt"
    model = NGramMLP()
    model.load_state_dict(torch.load(model_path, map_location=DEVICE))
    model.to(DEVICE)
    seqs = []

    for _ in range(N_SEQ):
        decoded = train_data.decode(mlp_inference(model=model, context=3, start_token=start_token, max_length=129))
        seqs.append(decoded)

    out_df = pd.DataFrame({"sequence": seqs})
    out_df.to_csv("results/sequences/mlp_sequences.csv", index=False)
    print("Saved generated sequences to: /results/sequences/mlp_sequences.csv")


elif model_name == "transformer":
    model_path = "results/models/Transformer.pt"
    ckpt = torch.load(model_path, map_location=DEVICE)
    model = TransformerModel(**ckpt["config"])
    model.load_state_dict(ckpt["state_dict"])
    model.to(DEVICE)
    seqs = []

    for _ in range(N_SEQ):
        decoded = train_data.decode(transformer_inference(model=model, start_token=start_token, max_length=129))
        seqs.append(decoded)

    out_df = pd.DataFrame({"sequence": seqs})
    out_df.to_csv("results/sequences/transformer_sequences.csv", index=False)
    print("Saved generated sequences to: /results/sequences/transformer_sequences.csv")


elif model_name == "guided_transformer":
    model_path = "results/models/Transformer_family_head.pt"
    ckpt = torch.load(model_path, map_location=DEVICE)
    model = TransformerModel(**ckpt["config"])
    model.load_state_dict(ckpt["state_dict"])
    model.to(DEVICE)

    ROOT_DIR = "results/sequences/classifier_transformer/"
    os.makedirs(ROOT_DIR, exist_ok=True)
    for fam in target_family:
        FAM_DIR = ROOT_DIR + f"target_{fam}/"
        os.makedirs(FAM_DIR, exist_ok=True)

        for lam in guidance_strength:
            OUT_PATH = FAM_DIR + f"lambda_{lam}.csv"
            seqs = []

            for _ in range(N_SEQ):
                decoded = train_data.decode(guided_transformer_inference(model=model, start_token=start_token, target_family=fam, guidance_strength=lam, max_length=129))
                seqs.append(decoded)

            out_df = pd.DataFrame({"sequence": seqs})
            out_df.to_csv(OUT_PATH, index=False)
            print(f"Saved generated sequences to: {OUT_PATH}")

elif model_name == "cfg_transformer":
    model_path = "results/models/Transformer_CFG.pt"
    ckpt = torch.load(model_path, map_location=DEVICE)
    model = TransformerCFG(**ckpt["config"])
    model.load_state_dict(ckpt["state_dict"])
    model.to(DEVICE)

    ROOT_DIR = "results/sequences/CFG_transformer/"
    os.makedirs(ROOT_DIR, exist_ok=True)
    for fam in target_family:
        FAM_DIR = ROOT_DIR + f"target_{fam}/"
        os.makedirs(FAM_DIR, exist_ok=True)

        for lam in guidance_strength:
            OUT_PATH = FAM_DIR + f"lambda_{lam}.csv"
            seqs = []

            for _ in range(N_SEQ):
                decoded = train_data.decode(cfg_transformer_inference(model=model, start_token=start_token, target_family=fam, guidance_strength=lam, max_length=129))
                seqs.append(decoded)

            out_df = pd.DataFrame({"sequence": seqs})
            out_df.to_csv(OUT_PATH, index=False)
            print(f"Saved generated sequences to: {OUT_PATH}")
else:
    print(f"model name {model_name} invalid")