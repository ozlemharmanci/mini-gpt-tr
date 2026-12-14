import time
from pathlib import Path

from src.bpe_tokenizer import BPETokenizer
from src.tokenizer import CharTokenizer

TRAIN = Path("data/wiki/train_20M.txt")
OUT_DIR = Path("data/wiki")

text = TRAIN.read_text(encoding="utf-8")

char_tok = CharTokenizer.from_text(text)
char_tok.save(OUT_DIR / "vocab_char.json")
print(f"Karakter tokenizer: {char_tok.vocab_size} token\n")

t0 = time.time()
bpe_tok = BPETokenizer.train(text, vocab_size=512)
bpe_tok.save(OUT_DIR / "vocab_bpe.json")
print(f"\nBPE eğitim süresi: {(time.time() - t0) / 60:.1f} dk")

val = Path("data/wiki/val.txt").read_text(encoding="utf-8")
print(f"Val sıkıştırma oranı: {len(val) / len(bpe_tok.encode(val)):.2f} karakter/token")

for word in [" geliyorum", " söyleyeceğiz", " gelemeyeceklermiş", " Türkiye'nin", " üniversitesi"]:
    print(f"{word!r:22} → {[bpe_tok.decode([i]) for i in bpe_tok.encode(word)]}")