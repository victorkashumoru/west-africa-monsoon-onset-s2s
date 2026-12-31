
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

# ============================================================
# 1. Load tensors
# ============================================================
inputs = np.load("model_inputs.npy")    # (23, 60, 47, 157, 15)
targets = np.load("model_targets.npy")  # (23, 47, 157)
masks = np.load("model_masks.npy")      # (23, 47, 157)
years = np.load("model_years.npy")

# Replace input NaNs with 0 (normalized mean)
inputs = np.nan_to_num(inputs, nan=0.0)
targets = np.nan_to_num(targets, nan=0.0)

# ============================================================
# 2. Dataset
# ============================================================
class OnsetDataset(Dataset):
    def __init__(self, idx):
        self.inputs = inputs[idx]    # (n, 60, 47, 157, 15)
        self.targets = targets[idx]  # (n, 47, 157)
        self.masks = masks[idx]      # (n, 47, 157)

    def __len__(self):
        return len(self.inputs)

    def __getitem__(self, i):
        # PyTorch expects (C, T, H, W) or (T, C, H, W)
        # Here: (60, 47, 157, 15) -> (15, 60, 47, 157)
        x = torch.from_numpy(self.inputs[i]).permute(3, 0, 1, 2).float()
        y = torch.from_numpy(self.targets[i]).float()
        m = torch.from_numpy(self.masks[i]).float()
        return x, y, m

train_idx = np.where(years <= 2018)[0]
val_idx = np.where((years >= 2019) & (years <= 2021))[0]
test_idx = np.where(years >= 2022)[0]

train_ds = OnsetDataset(train_idx)
val_ds = OnsetDataset(val_idx)
test_ds = OnsetDataset(test_idx)

train_loader = DataLoader(train_ds, batch_size=4, shuffle=True)
val_loader = DataLoader(val_ds, batch_size=4, shuffle=False)
test_loader = DataLoader(test_ds, batch_size=4, shuffle=False)

# ============================================================
# 3. ConvLSTM Model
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
        # x: (B, C, T, H, W)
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
        out = self.head(h[-1]).squeeze(1)  # (B, H, W)
        return out

model = ConvLSTM(in_channels=15, hidden_channels=32, n_layers=2)
print("Model parameters:", sum(p.numel() for p in model.parameters()))

# ============================================================
# 4. Training
# ============================================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
loss_fn = nn.MSELoss(reduction="none")

def masked_mse(pred, target, mask):
    loss = loss_fn(pred, target)
    loss = loss * mask
    return loss.sum() / (mask.sum() + 1e-8)

def evaluate(loader):
    model.eval()
    total_loss = 0.0
    n = 0
    with torch.no_grad():
        for x, y, m in loader:
            x, y, m = x.to(device), y.to(device), m.to(device)
            pred = model(x)
            loss = masked_mse(pred, y, m)
            total_loss += loss.item()
            n += 1
    return total_loss / max(n, 1)

EPOCHS = 50
best_val = float("inf")
for epoch in range(1, EPOCHS + 1):
    model.train()
    train_loss = 0.0
    n = 0
    for x, y, m in train_loader:
        x, y, m = x.to(device), y.to(device), m.to(device)
        optimizer.zero_grad()
        pred = model(x)
        loss = masked_mse(pred, y, m)
        loss.backward()
        optimizer.step()
        train_loss += loss.item()
        n += 1
    train_loss /= max(n, 1)
    val_loss = evaluate(val_loader)
    if val_loss < best_val:
        best_val = val_loss
        torch.save(model.state_dict(), "convlstm_best.pt")
    if epoch % 5 == 0 or epoch == 1:
        print(f"Epoch {epoch:3d}: train={train_loss:.4f}, val={val_loss:.4f}")

# ============================================================
# 5. Test evaluation
# ============================================================
model.load_state_dict(torch.load("convlstm_best.pt"))
model.eval()

all_preds = []
all_targets = []
all_masks = []
all_years = []

with torch.no_grad():
    for i, (x, y, m) in enumerate(test_loader):
        x = x.to(device)
        pred = model(x).cpu().numpy()
        all_preds.append(pred)
        all_targets.append(y.numpy())
        all_masks.append(m.numpy())
        all_years.append(years[test_idx[i]])

preds = np.concatenate(all_preds, axis=0)      # (4, 47, 157)
targs = np.concatenate(all_targets, axis=0)
msks = np.concatenate(all_masks, axis=0).astype(bool)
yrs = np.array(all_years)

np.save("test_predictions.npy", preds)
np.save("test_targets.npy", targs)
np.save("test_masks.npy", msks)
np.save("test_years.npy", yrs)
print("Saved test predictions")
