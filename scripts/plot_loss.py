import csv
from pathlib import Path

import matplotlib.pyplot as plt

LOG_FILE = Path("checkpoints/log.csv")
OUT_FILE = Path("assets/loss_curve.png")
BIGRAM_VAL = 2.488  # bigram baseline val loss

steps, train, val = [], [], []
with open(LOG_FILE, encoding="utf-8") as f:
    for row in csv.DictReader(f):
        steps.append(int(row["step"]))
        train.append(float(row["train_loss"]))
        val.append(float(row["val_loss"]))

best_i = val.index(min(val))

fig, ax = plt.subplots(figsize=(9, 5))
ax.plot(steps, train, label="Train loss", color="#4C72B0", linewidth=2)
ax.plot(steps, val, label="Val loss", color="#DD8452", linewidth=2)
ax.axhline(BIGRAM_VAL, color="gray", linestyle="--", linewidth=1,
           label=f"Bigram baseline ({BIGRAM_VAL:.2f})")
ax.axvline(steps[best_i], color="green", linestyle=":", linewidth=1.5)
ax.scatter(steps[best_i], val[best_i], color="green", zorder=5,
           label=f"En iyi model (adım {steps[best_i]}, val {val[best_i]:.3f})")
ax.axvspan(steps[best_i], steps[-1], color="red", alpha=0.06)
ax.text(steps[best_i] + 150, 3.6, "Overfitting bölgesi\n(val loss artıyor)",
        color="darkred", fontsize=10)

ax.set_xlabel("Eğitim adımı")
ax.set_ylabel("Cross-entropy loss")
ax.set_title("Mini-GPT (10.8M parametre) — Ömer Seyfettin derlemi")
ax.set_ylim(0, 4.8)
ax.grid(alpha=0.3)
ax.legend()

OUT_FILE.parent.mkdir(exist_ok=True)
fig.tight_layout()
fig.savefig(OUT_FILE, dpi=150)
print(f"Kaydedildi: {OUT_FILE}")