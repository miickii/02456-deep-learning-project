import matplotlib.pyplot as plt
import pandas as pd

data = pd.read_csv("results/eval/mlp_losses.csv")
best = data.loc[data["val_loss"].idxmin()]

fig, ax = plt.subplots(figsize=(5, 3.3), layout="constrained")

ax.plot(data["epoch"], data["train_loss"], color="#21618c", label="Training")
ax.plot(data["epoch"], data["val_loss"], color="#b34e12",
        linestyle="--", label="Validation")
ax.scatter(best["epoch"], best["val_loss"], color="#b34e12", zorder=3,
           label=f"Best validation (epoch {int(best['epoch'])})")

ax.set(xlabel="Epoch", ylabel="Next-token cross-entropy loss")
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False)

fig.savefig("results/eval/mlp_learning_curve.pdf")
plt.show()