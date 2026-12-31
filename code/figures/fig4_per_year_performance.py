import numpy as np
import matplotlib.pyplot as plt

preds = np.load("test_predictions.npy")   # (4, 47, 157)
targs = np.load("test_targets.npy")
msks = np.load("test_masks.npy").astype(bool)
yrs = np.load("test_years.npy")

fig, axes = plt.subplots(1, 2, figsize=(12, 4))

# (a) Regional mean predicted vs actual
reg_pred, reg_actual = [], []
for i in range(len(yrs)):
    reg_pred.append(np.nanmean(preds[i][msks[i]]))
    reg_actual.append(np.nanmean(targs[i][msks[i]]))

axes[0].plot(yrs, reg_actual, "o-", label="Actual", color="black")
axes[0].plot(yrs, reg_pred, "s--", label="Predicted (ConvLSTM)", color="tab:blue")
axes[0].axhline(0, color="gray", linestyle=":", linewidth=1)
axes[0].set_xlabel("Year")
axes[0].set_ylabel("Regional mean onset anomaly (days)")
axes[0].set_title("(a) Regional mean onset anomaly: predicted vs actual")
axes[0].legend()

# (b) Per-year RMSE vs climatology RMSE
rmse_list, clim_list = [], []
for i in range(len(yrs)):
    err = preds[i][msks[i]] - targs[i][msks[i]]
    rmse_list.append(np.sqrt(np.mean(err**2)))
    clim_list.append(np.sqrt(np.mean(targs[i][msks[i]]**2)))

x = np.arange(len(yrs))
axes[1].bar(x - 0.2, rmse_list, 0.4, label="Model RMSE", color="tab:blue")
axes[1].bar(x + 0.2, clim_list, 0.4, label="Climatology RMSE", color="tab:gray")
axes[1].set_xticks(x)
axes[1].set_xticklabels(yrs)
axes[1].set_ylabel("RMSE (days)")
axes[1].set_title("(b) Per-year test RMSE vs climatology")
axes[1].legend()

plt.tight_layout()
plt.savefig("fig4_per_year_performance.png", dpi=300)
print("Saved fig4_per_year_performance.png")
