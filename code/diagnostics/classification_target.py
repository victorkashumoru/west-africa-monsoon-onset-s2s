import numpy as np
from sklearn.linear_model import LogisticRegression

inputs = np.load("model_inputs_may1.npy")    # (23, 30, 47, 157, 15)
targets = np.load("model_targets_may1.npy")  # (23, 47, 157)
years = np.load("model_years_may1.npy")

# Bin anomalies into 3 classes: early (< -10), normal (-10 to 10), late (> 10)
classes = np.full_like(targets, np.nan, dtype=np.float32)
classes[targets < -10] = 0
classes[(targets >= -10) & (targets <= 10)] = 1
classes[targets > 10] = 2

print("Class distribution (valid cells):")
valid = ~np.isnan(classes)
for c in [0, 1, 2]:
    frac = ((classes == c) & valid).sum() / valid.sum()
    print(f"  Class {c}: {frac:.3f}")

X = inputs.mean(axis=1)            # (23, 47, 157, 15)
X_flat = X.reshape(23, -1, 15)
y_flat = classes.reshape(23, -1)
m_flat = ~np.isnan(y_flat)

train_idx = years <= 2018
test_idx = years >= 2022

preds = np.full_like(y_flat, np.nan)
for cell in range(X_flat.shape[1]):
    tr_valid = m_flat[train_idx, cell]
    if tr_valid.sum() < 5:
        continue
    y_tr_classes = y_flat[train_idx, cell][tr_valid]
    if len(np.unique(y_tr_classes)) < 2:
        continue
    X_tr = X_flat[train_idx, cell, :][tr_valid]
    X_te = X_flat[test_idx, cell, :]
    clf = LogisticRegression(max_iter=200)   # multi_class removed
    clf.fit(X_tr, y_tr_classes)
    preds[test_idx, cell] = clf.predict(X_te)

# Evaluate accuracy on valid test cells
test_valid = m_flat[test_idx] & ~np.isnan(preds[test_idx])
acc = (preds[test_idx][test_valid] == y_flat[test_idx][test_valid]).mean()
majority = y_flat[test_idx][test_valid]
baseline_acc = (majority == 1).mean()
print(f"\nClassification accuracy: {acc:.3f}")
print(f"Majority-class baseline: {baseline_acc:.3f}")
print(f"Skill (acc - baseline): {acc - baseline_acc:+.3f}")
print(f"Cells evaluated: {test_valid.sum()} / {m_flat[test_idx].sum()}")
