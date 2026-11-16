import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import os
import copy
from itertools import product

from protgen.data import ProteinDataset, IGNORE_INDEX, FAMILIES
from torch.utils.data import DataLoader

from protgen.models.mlp import NGramMLP
from protgen.models.transformer import TransformerModel, TransformerCFG


BATCH_SIZE = 1024
LR = 0.0005
EPOCHS = 200
PATIENCE = 5
CONTEXT = 3
SAVE_DIR = "results/models/"
os.makedirs(SAVE_DIR, exist_ok=True)

# Architecture hyperparameters

N_LAYERS = [1, 2, 4]
DROPOUT = [0.0, 0.1, 0.3]
EMBEDDING_DIM = [64, 128, 256]

HYPERPARAMETERS = [N_LAYERS, DROPOUT, EMBEDDING_DIM]


if torch.cuda.is_available():
    DEVICE = torch.device("cuda:0")
elif torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
else:
    DEVICE = torch.device("cpu")

print(f"Device: {DEVICE}")

NUM_WORKERS = 0

train_data = ProteinDataset(path_to_data="data/train.csv")
val_data = ProteinDataset(path_to_data="data/val.csv")
test_data = ProteinDataset(path_to_data="data/test.csv")

TRAIN_LOADER = DataLoader(train_data, batch_size=BATCH_SIZE, num_workers=NUM_WORKERS, shuffle=True)
VAL_LOADER = DataLoader(val_data, batch_size=BATCH_SIZE, num_workers=NUM_WORKERS, shuffle=False)
TEST_LOADER = DataLoader(test_data, batch_size=BATCH_SIZE, num_workers=NUM_WORKERS, shuffle=False)

def train_MLP(model, opt, context, epochs, device):

    train_losses, val_losses = [], []
    best_val_loss = 1e6
    best_model = model.state_dict()
    epochs_without_improvement = 0
    for epoch in range(epochs):

        if epochs_without_improvement >= PATIENCE:
            print(f"--- Early stopping ---")
            break

        train_loss = 0.0
        print(f"Starting epoch {epoch}")

        model.train()
        for x, x_shifted, _, _ in TRAIN_LOADER:
            x, x_shifted = x.to(device), x_shifted.to(device)
            windows = F.pad(input=x, pad=(context-1, 0), value=0).unfold(dimension=1, size=context, step=1)   # (B, L, context)
            inp = windows.reshape(-1, context)
            tgt = x_shifted.reshape(-1)
            keep = tgt != IGNORE_INDEX
            logits = model(inp[keep])
            loss = F.cross_entropy(logits, tgt[keep])
            
            opt.zero_grad()
            loss.backward()
            opt.step()

            train_loss += loss.detach().item()

        train_loss = train_loss / len(TRAIN_LOADER)
        train_losses.append(train_loss)

        model.eval()
        with torch.no_grad():
            val_loss = 0.0
            for x, x_shifted, _, _ in VAL_LOADER:
                    x, x_shifted = x.to(device), x_shifted.to(device)
                    windows = F.pad(input=x, pad=(context-1, 0), value=0).unfold(dimension=1, size=context, step=1)   # (B, L, context)
                    inp = windows.reshape(-1, context)
                    tgt = x_shifted.reshape(-1)
                    keep = tgt != IGNORE_INDEX
                    logits = model(inp[keep])
                    loss = F.cross_entropy(logits, tgt[keep])
            
                    val_loss += loss.detach().item()
            val_loss = val_loss / len(VAL_LOADER)
            val_losses.append(val_loss)
            if val_loss < best_val_loss:
                epochs_without_improvement = 0
                best_model = copy.deepcopy(model.state_dict())
                best_val_loss = val_loss
            else:
                epochs_without_improvement += 1

        print(f"train loss: {train_loss:.4f} \t val loss: {val_loss:.4f}")

    model.load_state_dict(best_model)
    model.eval()
    with torch.no_grad():
        test_loss = 0.0
        for x, x_shifted, _, _ in TEST_LOADER:
                x, x_shifted = x.to(device), x_shifted.to(device)
                windows = F.pad(input=x, pad=(context-1, 0), value=0).unfold(dimension=1, size=context, step=1)   # (B, L, context)
                inp = windows.reshape(-1, context)
                tgt = x_shifted.reshape(-1)
                keep = tgt != IGNORE_INDEX
                logits = model(inp[keep])
                loss = F.cross_entropy(logits, tgt[keep])
        
                test_loss += loss.detach().item()
        test_loss = test_loss / len(TEST_LOADER)

    print(f"Final test loss: {test_loss:.4f}")

    torch.save(best_model, SAVE_DIR+"3Gram_mlp.pt")
    print(f"Saved best model state dict to: {SAVE_DIR+'3Gram_mlp.pt'}")

def train_Transformer(model, opt, epochs, device):
    train_losses, val_losses = [], []
    best_val_loss = 1e6
    best_model = copy.deepcopy(model.state_dict())
    epochs_without_improvement = 0
    for epoch in range(epochs):

        if epochs_without_improvement >= PATIENCE:
            print(f"--- Early stopping (epoch ({epoch})) ---")
            break

        train_loss = 0.0

        model.train()
        for x, x_shifted, y, _ in TRAIN_LOADER:
            x, x_shifted, y = x.to(device), x_shifted.to(device), y.to(device)

            logits = model(x,y)
            loss = F.cross_entropy(logits.reshape(-1, 23), x_shifted.reshape(-1), ignore_index=IGNORE_INDEX)
            
            opt.zero_grad()
            loss.backward()
            opt.step()

            train_loss += loss.detach().item()

        train_loss = train_loss / len(TRAIN_LOADER)
        train_losses.append(train_loss)

        model.eval()
        with torch.no_grad():
            val_loss = 0.0
            for x, x_shifted, y, _ in VAL_LOADER:
                    x, x_shifted, y = x.to(device), x_shifted.to(device), y.to(device)
                    logits = model(x,y)
                    loss = F.cross_entropy(logits.reshape(-1, 23), x_shifted.reshape(-1), ignore_index=IGNORE_INDEX)
            
                    val_loss += loss.detach().item()
            val_loss = val_loss / len(VAL_LOADER)
            val_losses.append(val_loss)
            if val_loss < best_val_loss:
                epochs_without_improvement = 0
                best_model = copy.deepcopy(model.state_dict())
                best_val_loss = val_loss
            else:
                epochs_without_improvement += 1

        # print(f"train loss: {train_loss:.4f} \t val loss: {val_loss:.4f}")
    print(f"Best val loss: {best_val_loss}")
    model.load_state_dict(best_model)
    return best_val_loss

def hyperparameter_sweep(device, epochs):
    print("--- Performing hyperparameter sweep ---")
    print(f"Number of transformer layers: {N_LAYERS}")
    print(f"Dropout: {DROPOUT}")
    print(f"Embedding dimension (input): {EMBEDDING_DIM}")

    hyperparams = list(product(N_LAYERS, DROPOUT, EMBEDDING_DIM))
    val_losses = []
    result_rows = []
    best_val_loss, best_state = float("inf"), None
    for params in hyperparams:
        n_layers, dropout, embed_dim = params
        model = TransformerCFG(layers=n_layers, dropout=dropout, embedding_dim=embed_dim).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=LR)
        val_loss = train_Transformer(model, opt, epochs, device)
        val_losses.append(val_loss)
        result_rows.append({"num_layers": n_layers, "dropout": dropout, "embedding_dim": embed_dim, "val_loss": val_loss})
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())

    out_df = pd.DataFrame(result_rows)
    out_df.to_csv(f"results/models/hyperparameter_sweep_CFG.csv", index=False)

    # select parameters with lowest val loss
    n_layers, dropout, embed_dim = hyperparams[np.argmin(val_losses)]
    print("Best params found:")
    print(f"transformer layers: {n_layers} \t dropout: {dropout} \t embedding dimension: {embed_dim}")

    # rebuild best model from its saved weights
    config = dict(layers=n_layers, dropout=dropout, embedding_dim=embed_dim)
    model = TransformerCFG(**config).to(device)
    model.load_state_dict(best_state)

    torch.save({"state_dict": best_state, "config": config}, SAVE_DIR+"Transformer_CFG.pt")
    print(f"Saved best model state dict to: {SAVE_DIR+"Transformer_CFG.pt"}")

    test_loss = test_final_model(model, device)

    print(f"Final test loss: {test_loss:.4f}")


def test_final_model(model, device):
    model.eval()
    with torch.no_grad():
        test_loss = 0.0
        for x, x_shifted, y, _ in TEST_LOADER:
                x, x_shifted, y = x.to(device), x_shifted.to(device), y.to(device)
                logits = model(x,y)
                loss = F.cross_entropy(logits.reshape(-1, 23), x_shifted.reshape(-1), ignore_index=IGNORE_INDEX)
        
                test_loss += loss.detach().item()
        test_loss = test_loss / len(TEST_LOADER)

    return test_loss

def train_transformer_family_prediction(model, epochs, device, config):
    train_losses, val_losses = [], []
    best_val_loss = 1e6
    best_model = copy.deepcopy(model.state_dict())
    epochs_without_improvement = 0

    # Freeze all layers except the family prediction head
    for parameter in model.parameters():
        parameter.requires_grad = False
    for parameter in model.family_head.parameters():
        parameter.requires_grad = True

    opt = torch.optim.Adam(model.family_head.parameters(), lr=LR)
    for epoch in range(epochs):
    
            if epochs_without_improvement >= PATIENCE:
                print(f"--- Early stopping ---")
                break
    
            train_loss = 0.0
            print(f"Starting epoch {epoch}")
    
            model.eval() # disable dropout in the frozen transformer layers
            for x, _, y, _ in TRAIN_LOADER:
                x = x.to(device)
                y = y.to(device=device) # (B,)
                logits = model.forward_family(x) # (B, L, 3)

                targets = y[:, None].expand(-1, x.size(1)) # (B, L))
                valid = x >= 3 # only include amino acids

                loss = F.cross_entropy(logits[valid], targets[valid])
                
                opt.zero_grad()
                loss.backward()
                opt.step()
    
                train_loss += loss.detach().item()
    
            train_loss = train_loss / len(TRAIN_LOADER)
            train_losses.append(train_loss)
    
            model.eval()
            with torch.no_grad():
                val_loss = 0.0
                for x, _, y, _ in VAL_LOADER:
                    x = x.to(device)
                    y = y.to(device=device) # (B,)
                    logits = model.forward_family(x)

                    targets = y[:, None].expand(-1, x.size(1)) # (B, L))
                    valid = x >= 3 # only include amino acids
    
                    loss = F.cross_entropy(logits[valid], targets[valid])
            
                    val_loss += loss.detach().item()
                val_loss = val_loss / len(VAL_LOADER)
                val_losses.append(val_loss)
                if val_loss < best_val_loss:
                    epochs_without_improvement = 0
                    best_model = copy.deepcopy(model.state_dict())
                    best_val_loss = val_loss
                else:
                    epochs_without_improvement += 1
    
            print(f"train loss: {train_loss:.4f} \t val loss: {val_loss:.4f}")

    model.load_state_dict(best_model)
    model.eval()

    # Evaluate the classifier on the test sequences

    # Partial
    n_family_total_partial = [0,0,0]
    n_family_correct_partial = [0,0,0]

    # Clean
    n_family_total_clean = [0,0,0]
    n_family_correct_clean = [0,0,0]

    with torch.no_grad():
        test_loss = 0.0
        for x, _, y, lengths in TEST_LOADER:
            x = x.to(device)
            y = y.to(device=device) # (B,)
            logits = model.forward_family(x)
            targets = y[:, None].expand(-1, x.size(1)) # (B, L))
            valid = x >= 3 # only include amino acids            

            loss = F.cross_entropy(logits[valid], targets[valid])
        
            test_loss += loss.detach().item()

            last_logits = logits[torch.arange(x.size(0), device=device), lengths]  # (B, 3)
            preds_c = last_logits.argmax(-1)

            for i in range(3):
                # Partial sequences (eval at every step)
                mask_p = (targets == i) & valid
                n_family_total_partial[i] += mask_p.sum().item()
                n_family_correct_partial[i] += (logits[mask_p].argmax(-1) == i).sum().item()

                # Whole sequences (eval at last amino acid)
                mask_c = y == i                                    # (B,)
                n_family_total_clean[i] += mask_c.sum().item()
                n_family_correct_clean[i] += (preds_c[mask_c] == i).sum().item()



        test_loss = test_loss / len(TEST_LOADER)

        print(f"Final test loss: {test_loss:.4f} \n")

        # Compute test accuracy

        # Partial
        test_accuracy_p = sum(n_family_correct_partial) / sum(n_family_total_partial)
        fam_accs_p = [n_correct / n_total for n_correct, n_total in zip(n_family_correct_partial, n_family_total_partial)]

        # Clean
        test_accuracy_c = sum(n_family_correct_clean) / sum(n_family_total_clean)
        fam_accs_c = [n_correct / n_total for n_correct, n_total in zip(n_family_correct_clean, n_family_total_clean)]

        print("--- Partial test accuracy (prediction at every step in sequence) ---")
        print(f"Overall test acc: {test_accuracy_p * 100:.2f}% \n")
        for i in range(3):
            print(f"{FAMILIES[i]} test acc: {fam_accs_p[i] * 100:.2f}%")

        print("--- Clean test accuracy (prediction for whole sequence) ---")
        print(f"Overall test acc: {test_accuracy_c * 100:.2f}% \n")
        for i in range(3):
            print(f"{FAMILIES[i]} test acc: {fam_accs_c[i] * 100:.2f}%")

    torch.save({"state_dict": best_model, "config": config}, SAVE_DIR+"Transformer_family_head.pt")
    print(f"Saved best model state dict to: {SAVE_DIR+'Transformer_family_head.pt'}")

if __name__ == "__main__":
    # model = NGramMLP(context=CONTEXT).to(DEVICE)
    # opt = torch.optim.Adam(model.parameters(), lr=LR)

    # train_MLP(model=model, opt=opt, context=CONTEXT, epochs=EPOCHS, device=DEVICE)
    hyperparameter_sweep(DEVICE, EPOCHS)
    # Train transformer generation model
    # model = TransformerCFG().to(DEVICE)
    # model = TransformerModel().to(DEVICE)
    # opt = torch.optim.Adam(model.parameters(), lr=LR)

    # train_Transformer(model=model, opt=opt, epochs=EPOCHS, device=DEVICE)
    # test_final_model(model=model, device=DEVICE)

    # Train transformer family prediction head
    # ckpt = torch.load(SAVE_DIR+"Transformer.pt")
    # model = TransformerModel(**ckpt["config"]).to(DEVICE)
    # model.load_state_dict(ckpt["state_dict"])
    # train_transformer_family_prediction(model=model, epochs=EPOCHS, device=DEVICE, config=ckpt["config"])