import json
from pathlib import Path

import matplotlib.pyplot as plt

EXP = Path("experiments")
OUT = Path("assets/scaling.png")
SIZES = [1, 5, 20]  # milyon karakter


def per_char(name):
    s = EXP / name / "summary.json"
    return json.loads(s.read_text(encoding="utf-8"))["best_val_loss_per_char"]


char_5k = [per_char(f"wiki_char_{s}M") for s in SIZES]
# 1M'de erken durma oldu → hesaplama eşitleme gerekmedi, aynı sonuç
char_eq = [char_5k[0]] + [per_char(f"wiki_char_{s}M_10k") for s in SIZES[1:]]
bpe = [per_char(f"wiki_bpe_{s}M") for s in SIZES]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

# Sol: veri boyutu - loss
ax1.plot(SIZES, char_5k, "o--", color="#4C72B0", alpha=0.5, label="Karakter (5k adım)")
ax1.plot(SIZES, char_eq, "o-", color="#4C72B0", linewidth=2.5, label="Karakter (hesaplama eşit, 10k adım)")
ax1.plot(SIZES, bpe, "s-", color="#DD8452", linewidth=2.5, label="BPE-512 (5k adım)")
ax1.set_xscale("log")
ax1.set_xticks(SIZES)
ax1.set_xticklabels([f"{s}M" for s in SIZES])
ax1.set_xlabel("Eğitim verisi (karakter, log ölçek)")
ax1.set_ylabel("Val loss (karakter başına)")
ax1.set_title("Veri büyüdükçe karakter ve BPE")
ax1.grid(alpha=0.3)
ax1.legend()

# Sağ: fark (BPE - karakter); negatif = BPE daha iyi
gap_naive = [b - c for b, c in zip(bpe, char_5k)]
gap_eq = [b - c for b, c in zip(bpe, char_eq)]
x = range(len(SIZES))
w = 0.38
ax2.bar([i - w / 2 for i in x], gap_naive, w, color="#C44E52", alpha=0.45, label="Eşitlenmemiş karşılaştırma")
ax2.bar([i + w / 2 for i in x], gap_eq, w, color="#C44E52", label="Hesaplama eşit karşılaştırma")
ax2.axhline(0, color="black", linewidth=0.8)
ax2.set_xticks(list(x))
ax2.set_xticklabels([f"{s}M" for s in SIZES])
ax2.set_xlabel("Eğitim verisi")
ax2.set_ylabel("BPE − Karakter  (negatif = BPE daha iyi)")
ax2.set_title("BPE avantajı ve hesaplama eşitlemenin etkisi")
ax2.grid(alpha=0.3, axis="y")
ax2.legend(loc="lower left")
ax2.set_ylim(min(gap_naive) - 0.03, max(gap_naive) + 0.02)
for i, (g1, g2) in enumerate(zip(gap_naive, gap_eq)):
    ax2.text(i - w / 2, g1 + (0.004 if g1 > 0 else -0.012), f"{g1:+.3f}", ha="center", fontsize=9)
    ax2.text(i + w / 2, g2 + (0.004 if g2 > 0 else -0.012), f"{g2:+.3f}", ha="center", fontsize=9)

fig.suptitle("Türkçe Wikipedia ölçeklendirme deneyi — 10.8M parametreli GPT", fontsize=13)
fig.tight_layout()
OUT.parent.mkdir(exist_ok=True)
fig.savefig(OUT, dpi=150)
print(f"Kaydedildi: {OUT}\n")

print("| Veri | Karakter (5k) | Karakter (hesaplama eşit) | BPE-512 | Fark (eşit) |")
print("|---|---|---|---|---|")
for s, c5, ce, b in zip(SIZES, char_5k, char_eq, bpe):
    print(f"| {s}M | {c5:.3f} | {ce:.3f} | {b:.3f} | {b - ce:+.3f} |")