import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

# ============================================================
# 1. Load tensors
# ============================================================
inputs = np.load("model_inputs.npy")
targets = np.load("model_targets.npy")
masks = np.load("model_masks.npy")
years = np.load("model_years.npy")

inputs = np.nan_to_num(inputs, nan=0.0)
targets = np.nan_to_num(targets, nan=0.0)

# ============================================================
# 2. Dataset
# ============================================================
class OnsetDataset(Dataset):
    def __init__(self, idx):
        self.inputs = inputs[idx]
        self.targets = targets[idx]
        self.masks = masks[idx]

    def __len__(self):
        return len(self.inputs)

    def __getitem__(self, i):
        x = torch.from_numpy(self.inputs[i]).permute(3, 0, 1, 2).float()
        y = torch.from_numpy(self.targets[i]).float()
        m = torch.from_numpy(self.masks[i]).float()
        return x, y, m

test_idx = np.where(years >= 2022)[0]
test_ds = OnsetDataset(test_idx)
test_loader = DataLoader(test_ds, batch_size=4, shuffle=False)

# ============================================================
# 3. Model (must match training architecture exactly)
# ============================================================
class ConvLSTMCell(nn.Module):
    def __init__(self, in_channels, hidden_channels, kernel_size=3):
        super().__init__()
        self.hidden_channels = hidden_channels
        self.conv = nn.Conv2d(in_channels + hidden_channels, 4 * hidden_channels,
                              kernel_size, padding=1)

    def forward(self, x, h, c):
        combined = torch.cat([x, h], dim=1)
        gates = self.conv(combined)
        i, f, o, g = torch.chunk(gates, 4, dim=1)
        i = torch.sigmoid(i)
        f = torch.sigmoid(f)
        o = torch.sigmoid(o)
        g = torch.tanh(g)
        c_next = f * c + i * g
        h_next = o * torch.tanh(c_next)
        return h_next, c_next

class ConvLSTM(nn.Module):
    def __init__(self, in_channels, hidden_channels, n_layers=2):
        super().__init__()
        self.cells = nn.ModuleList()
        self.cells.append(ConvLSTMCell(in_channels, hidden_channels))
        for _ in range(n_layers - 1):
            self.cells.append(ConvLSTMCell(hidden_channels, hidden_channels))
        self.hidden_channels = hidden_channels
        self.n_layers = n_layers
        self.head = nn.Conv2d(hidden_channels, 1, kernel_size=1)

    def forward(self, x):
        B, C, T, H, W = x.shape
        h = [torch.zeros(B, self.hidden_channels, H, W, device=x.device)
             for _ in range(self.n_layers)]
        c = [torch.zeros(B, self.hidden_channels, H, W, device=x.device)
             for _ in range(self.n_layers)]
        for t in range(T):
            inp = x[:, :, t]
            for l in range(self.n_layers):
                h[l], c[l] = self.cells[l](inp, h[l], c[l])
                inp = h[l]
        return self.head(h[-1]).squeeze(1)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = ConvLSTM(in_channels=15, hidden_channels=32, n_layers=2).to(device)
model.load_state_dict(torch.load("convlstm_best.pt", map_location=device))
model.eval()

# ============================================================
# 4. Run test set and save all predictions
# ============================================================
all_preds = []
all_targets = []
all_masks = []

with torch.no_grad():
    for x, y, m in test_loader:
        x = x.to(device)
        pred = model(x).cpu().numpy()
        all_preds.append(pred)
        all_targets.append(y.numpy())
        all_masks.append(m.numpy())

preds = np.concatenate(all_preds, axis=0)      # (4, 47, 157)
targs = np.concatenate(all_targets, axis=0)
msks = np.concatenate(all_masks, axis=0).astype(bool)
yrs = years[test_idx]                          # (4,) — 2022, 2023, 2024, 2025

np.save("test_predictions.npy", preds)
np.save("test_targets.npy", targs)
np.save("test_masks.npy", msks)
np.save("test_years.npy", yrs)

print("Saved test arrays:")
print("  predictions:", preds.shape)
print("  targets:", targs.shape)
print("  masks:", msks.shape)
print("  years:", yrs)

# ============================================================
# 5. Per-year RMSE
# ============================================================
print("\nPer-year test RMSE:")
for i, year in enumerate(yrs):
    valid = msks[i]
    err = preds[i][valid] - targs[i][valid]
    rmse = np.sqrt(np.mean(err**2))
    clim_rmse = np.sqrt(np.mean(targs[i][valid]**2))
    skill = 1 - rmse / clim_rmse
    print(f"  {year}: RMSE={rmse:.2f}, climatology={clim_rmse:.2f}, skill={skill:+.3f}")

# Overall
valid_all = msks
err_all = (preds - targs)[valid_all]
overall_rmse = np.sqrt(np.mean(err_all**2))
overall_clim = np.sqrt(np.mean(targs[valid_all]**2))
print(f"\nOverall test RMSE: {overall_rmse:.2f}")
print(f"Overall climatology: {overall_clim:.2f}")
print(f"Overall skill: {1 - overall_rmse/overall_clim:+.3f}")
