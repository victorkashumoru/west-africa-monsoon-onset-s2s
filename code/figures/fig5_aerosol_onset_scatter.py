import numpy as np
import matplotlib.pyplot as plt

inputs = np.load("model_inputs_may1_05deg.npy")    # (23, 30, 23, 78, 15)
targets = np.load("model_targets_may1_05deg.npy")  # (23, 23, 78)
lat = np.load("lat_05deg.npy")
sahel_mask = (lat >= 10) & (lat <= 16)

aer_names = ["Total AOD", "Dust AOD", "Organic matter AOD"]
aer_idx = [11, 12, 13]

regional_target = np.nanmean(targets[:, sahel_mask, :], axis=(1, 2))  # (23,)

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for k, (idx, name) in enumerate(zip(aer_idx, aer_names)):
    aer_slice = inputs[:, :, :, :, idx]                      # (23, 30, 23, 78)
    regional_aer = np.nanmean(aer_slice[:, :, sahel_mask, :], axis=(1, 2, 3))  # (23,)
    valid = ~np.isnan(regional_aer) & ~np.isnan(regional_target)
    r = np.corrcoef(regional_aer[valid], regional_target[valid])[0, 1]
    axes[k].scatter(regional_aer[valid], regional_target[valid], color="tab:blue", alpha=0.7)
    axes[k].axhline(0, color="gray", linestyle=":", linewidth=1)
    axes[k].axvline(0, color="gray", linestyle=":", linewidth=1)
    axes[k].set_xlabel(f"Regional mean {name}")
    axes[k].set_ylabel("Regional mean onset anomaly (days)")
    axes[k].set_title(f"({chr(97+k)}) {name}, r = {r:.2f}")

plt.tight_layout()
plt.savefig("fig5_aerosol_onset_scatter.png", dpi=300)
print("Saved fig5_aerosol_onset_scatter.png")
