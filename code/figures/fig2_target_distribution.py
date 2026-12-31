import numpy as np
import matplotlib.pyplot as plt

targets = np.load("model_targets_may1.npy")  # (23, 47, 157)
masks = np.load("model_masks_may1.npy")
valid = targets[masks]

fig, axes = plt.subplots(1, 3, figsize=(15, 4))

# (a) Histogram of onset anomaly
axes[0].hist(valid, bins=60, color="steelblue", edgecolor="black", alpha=0.7)
axes[0].axvline(0, color="red", linestyle="--", linewidth=1)
axes[0].set_xlabel("Onset day anomaly (days)")
axes[0].set_ylabel("Count")
axes[0].set_title("(a) Onset anomaly distribution")

# (b) Interannual std per cell
cell_std = np.nanstd(targets, axis=0)
im1 = axes[1].imshow(cell_std, origin="lower", cmap="Reds")
axes[1].set_title("(b) Interannual std of onset anomaly (days)")
plt.colorbar(im1, ax=axes[1], shrink=0.8)

# (c) Valid fraction per cell
valid_frac = masks.mean(axis=0)
im2 = axes[2].imshow(valid_frac, origin="lower", cmap="Greens")
axes[2].set_title("(c) Fraction of years with valid onset")
plt.colorbar(im2, ax=axes[2], shrink=0.8)

plt.tight_layout()
plt.savefig("fig2_target_distribution.png", dpi=300)
print("Saved fig2_target_distribution.png")
