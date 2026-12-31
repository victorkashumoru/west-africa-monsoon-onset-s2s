import matplotlib.pyplot as plt

# Replace with your actual epoch losses from the baseline run
epochs = [1, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50]
train_loss = [250.20, 247.59, 242.17, 233.79, 226.28, 221.90, 216.23, 203.89, 196.03, 190.07, 181.75]
val_loss = [191.06, 191.53, 192.77, 195.74, 199.53, 203.24, 201.65, 207.16, 219.53, 218.29, 229.96]

plt.figure(figsize=(7, 4))
plt.plot(epochs, train_loss, "o-", label="Train loss")
plt.plot(epochs, val_loss, "s--", label="Validation loss")
plt.xlabel("Epoch")
plt.ylabel("Masked MSE loss")
plt.title("ConvLSTM training curve (overfitting after epoch 1)")
plt.legend()
plt.tight_layout()
plt.savefig("fig7_training_curve.png", dpi=300)
print("Saved fig7_training_curve.png")
