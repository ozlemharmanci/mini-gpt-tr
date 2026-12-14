import random
import re
from pathlib import Path

import pandas as pd
import requests

from src.text_utils import normalize_chars, normalize_whitespace

URL = ("https://huggingface.co/datasets/wikimedia/wikipedia/resolve/main/"
       "20231101.tr/train-00000-of-00002.parquet")
RAW_DIR = Path("data/raw/wiki")
PARQUET = RAW_DIR / "tr_wiki_part0.parquet"
OUT_DIR = Path("data/wiki")
HEADERS = {"User-Agent": "mini-gpt-tr/0.1 (https://github.com/ozlemharmanci/mini-gpt-tr)"}

VAL_CHARS = 1_000_000
TRAIN_SIZES = {"1M": 1_000_000, "5M": 5_000_000, "20M": 20_000_000}
MIN_ARTICLE_CHARS = 1000
MAX_FOREIGN_RATIO = 0.02
SEED = 42

ALLOWED = set(
    "abcçdefgğhıijklmnoöprsştuüvyzqwx"
    "ABCÇDEFGĞHIİJKLMNOÖPRSŞTUÜVYZQWX"
    "âîûÂÎÛ"
    "0123456789"
    " \n.,;:!?'\"()-—–/%&"
)
STOP_HEADINGS = {"kaynakça", "kaynaklar", "dış bağlantılar", "ayrıca bakınız",
                 "notlar", "dipnotlar", "galeri"}


def download():
    if PARQUET.exists():
        print(f"Zaten var: {PARQUET}")
        return
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    tmp = PARQUET.with_suffix(".part")
    with requests.get(URL, headers=HEADERS, stream=True, timeout=60) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        done = 0
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 20):
                f.write(chunk)
                done += len(chunk)
                if total:
                    print(f"\r{done / 1e6:6.0f} / {total / 1e6:.0f} MB", end="")
    tmp.rename(PARQUET)
    print(f"\nİndirildi: {PARQUET}")


def is_heading(line: str) -> bool:
    """Kısa ve noktalama işaretiyle bitmeyen satırlar başlıktır."""
    return len(line.split()) < 5 and not line.endswith((".", "!", "?", ":", '"'))


def clean_article(text: str) -> str:
    text = normalize_chars(text)
    kept = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            kept.append("")
            continue
        if line.lower().rstrip(":") in STOP_HEADINGS:
            break                                   # kaynakça vb. → maddenin geri kalanını at
        if is_heading(line):
            continue
        foreign = sum(ch not in ALLOWED for ch in line)
        if foreign / len(line) > MAX_FOREIGN_RATIO:
            continue                                # yabancı karakteri çok olan paragrafı at
        kept.append("".join(ch for ch in line if ch in ALLOWED))
    return normalize_whitespace("\n".join(kept))


def build_splits():
    df = pd.read_parquet(PARQUET, columns=["text"])
    texts = df["text"].tolist()
    random.Random(SEED).shuffle(texts)

    val, train = [], []
    val_len, train_len = 0, 0
    target_train = max(TRAIN_SIZES.values())
    used, skipped = 0, 0

    for raw in texts:
        if train_len >= target_train:
            break
        used += 1
        art = clean_article(raw)
        if len(art) < MIN_ARTICLE_CHARS:
            skipped += 1
            continue
        if val_len < VAL_CHARS:
            val.append(art)
            val_len += len(art) + 3
        else:
            train.append(art)
            train_len += len(art) + 3

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sep = "\n\n\n"
    val_text = sep.join(val)[:VAL_CHARS]
    (OUT_DIR / "val.txt").write_text(val_text, encoding="utf-8")

    full_train = sep.join(train)
    for name, size in TRAIN_SIZES.items():
        (OUT_DIR / f"train_{name}.txt").write_text(full_train[:size], encoding="utf-8")

    print(f"İncelenen madde : {used:,} (kısa olduğu için atılan: {skipped:,})")
    print(f"Val             : {len(val):,} madde, {len(val_text):,} karakter")
    print(f"Train (20M)     : {len(train):,} madde")
    print(f"Farklı karakter : {len(set(full_train[:20_000_000]))}")
    for name in TRAIN_SIZES:
        p = OUT_DIR / f"train_{name}.txt"
        print(f"  {p}: {len(p.read_text(encoding='utf-8')):,} karakter")

    print("\n" + "=" * 60)
    print("Temizlenmiş örnek:\n")
    print(train[0][:1000])


if __name__ == "__main__":
    download()
    build_splits()