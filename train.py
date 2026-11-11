import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import os
import copy

from protgen.data import ProteinDataset, IGNORE_INDEX, FAMILIES
from torch.utils.data import DataLoader

from protgen.models.mlp import NGramMLP
from protgen.models.transformer import TransformerModel


BATCH_SIZE = 32
LR = 0.001
EPOCHS = 5
PATIENCE = 5
CONTEXT = 3
SAVE_DIR = "results/models/"
os.makedirs(SAVE_DIR, exist_ok=True)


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
    print(f"Saved best model state dict to: {SAVE_DIR+"3Gram_mlp.pt"}")

def train_Transformer(model, opt, epochs, device):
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
            logits = model(x)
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
            for x, x_shifted, _, _ in VAL_LOADER:
                    x, x_shifted = x.to(device), x_shifted.to(device)
                    logits = model(x)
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

        print(f"train loss: {train_loss:.4f} \t val loss: {val_loss:.4f}")

    model.load_state_dict(best_model)
    model.eval()
    with torch.no_grad():
        test_loss = 0.0
        for x, x_shifted, _, _ in TEST_LOADER:
                x, x_shifted = x.to(device), x_shifted.to(device)
                logits = model(x)
                loss = F.cross_entropy(logits.reshape(-1, 23), x_shifted.reshape(-1), ignore_index=IGNORE_INDEX)
        
                test_loss += loss.detach().item()
        test_loss = test_loss / len(TEST_LOADER)

    print(f"Final test loss: {test_loss:.4f}")

    torch.save(best_model, SAVE_DIR+"Transformer.pt")
    print(f"Saved best model state dict to: {SAVE_DIR+"Transformer.pt"}")

def train_transformer_family_prediction(model, epochs, device):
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
    with torch.no_grad():
        test_loss = 0.0
        for x, _, y, _ in TEST_LOADER:
            x = x.to(device)
            y = y.to(device=device) # (B,)
            logits = model.forward_family(x)
            targets = y[:, None].expand(-1, x.size(1)) # (B, L))
            valid = x >= 3 # only include amino acids

            loss = F.cross_entropy(logits[valid], targets[valid])
        
            test_loss += loss.detach().item()

        test_loss = test_loss / len(TEST_LOADER)

    torch.save(best_model, SAVE_DIR+"Transformer_family_head.pt")
    print(f"Saved best model state dict to: {SAVE_DIR+'Transformer_family_head.pt'}")

if __name__ == "__main__":
    # model = NGramMLP(context=CONTEXT).to(DEVICE)
    # opt = torch.optim.Adam(model.parameters(), lr=LR)

    # train_MLP(model=model, opt=opt, context=CONTEXT, epochs=EPOCHS, device=DEVICE)
    
    # Train transformer generation model
    # model = TransformerModel().to(DEVICE)
    # opt = torch.optim.Adam(model.parameters(), lr=LR)

    # train_Transformer(model=model, opt=opt, epochs=EPOCHS, device=DEVICE)

    # Train transformer family prediction head
    model = TransformerModel().to(DEVICE)
    model.load_state_dict(torch.load(SAVE_DIR+"Transformer.pt"))
    train_transformer_family_prediction(model=model, epochs=EPOCHS, device=DEVICE)
