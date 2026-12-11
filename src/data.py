from pathlib import Path

import torch

from src.tokenizer import CharTokenizer


class TextDataset:
    """Metni tensöre çevirir, train/val olarak böler ve rastgele batch üretir."""

    def __init__(self, path: str, tokenizer: CharTokenizer, val_ratio: float = 0.1):
        text = Path(path).read_text(encoding="utf-8")
        data = torch.tensor(tokenizer.encode(text), dtype=torch.long)

        n = int(len(data) * (1 - val_ratio))
        self.train_data = data[:n]
        self.val_data = data[n:]

    def get_batch(self, split: str, batch_size: int, block_size: int, device: str):
        data = self.train_data if split == "train" else self.val_data

        # Rastgele başlangıç noktaları seç
        ix = torch.randint(len(data) - block_size, (batch_size,))

        x = torch.stack([data[i : i + block_size] for i in ix])
        y = torch.stack([data[i + 1 : i + block_size + 1] for i in ix])
        return x.to(device), y.to(device)


if __name__ == "__main__":
    tok = CharTokenizer.load("data/vocab.json")
    ds = TextDataset("data/edebiyat.txt", tok)

    print(f"Train: {len(ds.train_data):,} token")
    print(f"Val  : {len(ds.val_data):,} token\n")

    x, y = ds.get_batch("train", batch_size=2, block_size=16, device="cpu")
    print(f"x şekli: {tuple(x.shape)}")
    for i in range(2):
        print(f"\nx[{i}]: {tok.decode(x[i].tolist())!r}")
        print(f"y[{i}]: {tok.decode(y[i].tolist())!r}")