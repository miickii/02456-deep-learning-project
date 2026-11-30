from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import os
from protgen.metrics import NearestFinder
from protgen.data.make_data import FAMILIES

EVAL_DIR = "results/eval/"
OUT_DIR = "results/figures/"
os.makedirs(OUT_DIR, exist_ok=True)
OUT_PATH = OUT_DIR + "eval_metrics.png"

# one nearest-sequence finder per family, over that family's training sequences only
train = pd.read_csv("data/train.csv")
finders = [NearestFinder(train.loc[train["family"] == family, "sequence"]) for family in FAMILIES]


# function for finding the relevant metrics
def metrics(model_dir, target=None):
    summary = pd.read_csv(model_dir + "summary.csv")
    nearest_identity_median = summary["nearest_identity_median"].to_numpy()[0]
    if target is not None:  # nearest identity against the target family only
        valid = pd.read_csv(model_dir + "eval.csv").query("valid")["sequence"]
        nearest_identity_median = np.nanmedian([finders[target].nearest(s)[1] for s in valid])
    mean_plddt = summary["mean_plddt"].to_numpy()[0]
    return {"nearest_identity_median": nearest_identity_median, "mean_plddt": mean_plddt}

# One row for each metric (mean length, nearest_identity_median, mean_plddt)
fig, axes = plt.subplots(2, 2, figsize=(14,10), sharex=True, sharey="row")

mlp_dir = EVAL_DIR + "mlp_sequences/"
transformer_dir = EVAL_DIR + "transformer_sequences/"
classifier_transformer_dirs = [EVAL_DIR + f"classifier_transformer/target_{target}/lambda_{lambda_}/" for target in [0,1,2] for lambda_ in [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0]]
cfg_dirs = [EVAL_DIR + f"CFG_transformer/target_{target}/lambda_{lambda_}/" for target in [0,1,2] for lambda_ in [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0]]

lambdas_ = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0]
targets = [0,1,2]
n = len(lambdas_)

mlp_metrics = metrics(mlp_dir)
transformer_metrics = metrics(transformer_dir)
for c in range(2):
    axes[0, c].axhline(mlp_metrics["nearest_identity_median"], color="black", linestyle=":", label="MLP")
    axes[0, c].axhline(transformer_metrics["nearest_identity_median"], color="red", linestyle=":", label="Transformer")
    axes[1, c].axhline(mlp_metrics["mean_plddt"], color="black", linestyle=":", label="MLP")
    axes[1, c].axhline(transformer_metrics["mean_plddt"], color="red", linestyle=":", label="Transformer")

for target in targets:
    NI = np.zeros((2, n)) # nearest identity medians
    P = np.zeros((2, n)) # mean plddt
    for i in range(n):
        j = target * n + i
        m = metrics(classifier_transformer_dirs[j], target)
        m_cfg = metrics(cfg_dirs[j], target)
        NI[0, i] = m["nearest_identity_median"]
        NI[1, i] = m_cfg["nearest_identity_median"]
        P[0, i] = m["mean_plddt"]
        P[1, i] = m_cfg["mean_plddt"]
    axes[0, 0].plot(lambdas_, NI[0,:], color=f"C{target}", label=f"target {target} ({FAMILIES[target]})")
    axes[0, 1].plot(lambdas_, NI[1,:], color=f"C{target}", label=f"target {target} ({FAMILIES[target]})")
    axes[0, 0].plot(lambdas_[NI[0].argmax()], NI[0].max(), "*", color=f"C{target}", markersize=15)
    axes[0, 1].plot(lambdas_[NI[1].argmax()], NI[1].max(), "*", color=f"C{target}", markersize=15)

    axes[1, 0].plot(lambdas_, P[0,:], color=f"C{target}", label=f"target {target} ({FAMILIES[target]})")
    axes[1, 1].plot(lambdas_, P[1,:], color=f"C{target}", label=f"target {target} ({FAMILIES[target]})")
    axes[1, 0].plot(lambdas_[P[0].argmax()], P[0].max(), "*", color=f"C{target}", markersize=15)
    axes[1, 1].plot(lambdas_[P[1].argmax()], P[1].max(), "*", color=f"C{target}", markersize=15)

axes[0, 0].set_title("Classifier guided")
axes[0, 1].set_title("CFG")
axes[0, 0].set_ylabel("Nearest identity median")
axes[1, 0].set_ylabel("Mean pLDDT score")
axes[0, 0].legend()
axes[1, 0].set_xlabel(r"guidance strength $\lambda$")
axes[1, 1].set_xlabel(r"guidance strength $\lambda$")

axes[1, 0].set_xscale("log")
axes[1, 0].set_xticks(lambdas_)
axes[1, 0].set_xticklabels([f"{lam:g}" for lam in lambdas_])
axes[1, 0].minorticks_off()
for ax in axes.flat:
    ax.grid(alpha=0.3)

fig.tight_layout()
fig.savefig(OUT_PATH)
print(f"Saved plot to: {OUT_PATH}")
