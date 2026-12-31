import numpy as np
import matplotlib.pyplot as plt

configs = [
    ("ConvLSTM 0.25° Apr1", -0.009),
    ("Ridge 0.25° Apr1", -0.101),
    ("Ridge 0.25° May1", -0.095),
    ("Logistic 0.25° May1", -0.056),
    ("Ridge 0.5° May1", -0.094),
    ("Logistic 0.5° May1", -0.063),
    ("Aerosol-only 0.5°", -0.085),
    ("Regional mean 0.5°", -0.263),
    ("Persistence", -0.103),
]

names = [c[0] for c in configs]
skills = [c[1] for c in configs]

colors = ["#1f77b4" if "ConvLSTM" in n else
          "#ff7f0e" if "Ridge" in n else
          "#2ca02c" if "Logistic" in n else
          "#d62728" if "Aerosol" in n else
          "#9467bd" if "Regional" in n else
          "#8c564b" for n in names]

fig, ax = plt.subplots(figsize=(10, 5.5))
bars = ax.barh(range(len(names)), skills, color=colors, edgecolor="black")
ax.axvline(0, color="black", linewidth=1.5, linestyle="--")
ax.set_yticks(range(len(names)))
ax.set_yticklabels(names, fontsize=10)
ax.set_xlabel("Skill score (1 − RMSE/RMSE_climatology)", fontsize=11)
ax.set_title("Diagnostic matrix: all configurations fail to beat climatology", fontsize=12)
ax.invert_yaxis()

# Extend x-axis to give room for labels
ax.set_xlim(min(skills) - 0.05, 0.05)

for i, (bar, s) in enumerate(zip(bars, skills)):
    if s < -0.15:
        # Long negative bar: text inside the bar
        ax.text(s + 0.02, i, f"{s:+.3f}", va="center", ha="left",
                fontsize=9, color="white", fontweight="bold")
    elif s < 0:
        ax.text(s - 0.01, i, f"{s:+.3f}", va="center", ha="right", fontsize=9)
    else:
        ax.text(s + 0.01, i, f"{s:+.3f}", va="center", ha="left", fontsize=9)

plt.subplots_adjust(left=0.28, right=0.98, top=0.92, bottom=0.12)
plt.savefig("fig3_diagnostic_matrix.png", dpi=300)
print("Saved fig3_diagnostic_matrix.png")
