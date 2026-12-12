import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt

EXP_DIR = Path("experiments")
OUT_FILE = Path("assets/experiments.png")
BIGRAM_VAL = 2.488

LABELS = {
    "baseline": "Baseline (10.8M, dropout 0.2)",
    "dropout03": "Dropout 0.3 (10.8M)",
    "kucuk": "Küçük model (3.2M)",
}
COLORS = {"baseline": "#4C72B0", "dropout03": "#DD8452", "kucuk": "#55A868"}


def read_log(path):
    steps, train, val = [], [], []
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            steps.append(int(row["step"]))
            train.append(float(row["train_loss"]))
            val.append(float(row["val_loss"]))
    return steps, train, val


fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5), sharey=True)

for name, label in LABELS.items():
    log = EXP_DIR / name / "log.csv"
    if not log.exists():
        continue
    steps, train, val = read_log(log)
    c = COLORS[name]
    ax1.plot(steps, val, color=c, linewidth=2, label=label)
    best = val.index(min(val))
    ax1.scatter(steps[best], val[best], color=c, zorder=5, s=50)
    ax2.plot(steps, train, color=c, linewidth=2, linestyle="--", label=label)

for ax in (ax1, ax2):
    ax.axhline(BIGRAM_VAL, color="gray", linestyle=":", linewidth=1, label="Bigram baseline")
    ax.set_xlabel("Eğitim adımı")
    ax.grid(alpha=0.3)
    ax.set_ylim(0, 3.0)

ax1.set_title("Val loss (noktalar: en iyi model)")
ax1.set_ylabel("Cross-entropy loss")
ax1.legend()
ax2.set_title("Train loss")

fig.suptitle("Mini-GPT deneyleri — Ömer Seyfettin derlemi (677K karakter)", fontsize=13)
OUT_FILE.parent.mkdir(exist_ok=True)
fig.tight_layout()
fig.savefig(OUT_FILE, dpi=150)
print(f"Kaydedildi: {OUT_FILE}\n")

# Özet tablosu (README'ye kopyalanabilir)
print("| Deney | Parametre | En iyi val loss | Adım | Süre (dk) |")
print("|---|---|---|---|---|")
for name in LABELS:
    s = EXP_DIR / name / "summary.json"
    if s.exists():
        d = json.loads(s.read_text(encoding="utf-8"))
        print(f"| {name} | {d['params_M']}M | {d['best_val_loss']:.3f} | "
              f"{d['best_step']} | {d['minutes']} |")