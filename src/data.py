from pathlib import Path

import torch


class TextDataset:
    """Metni tensöre çevirir ve rastgele batch üretir.

    val_path verilirse val seti o dosyadan okunur (Wikipedia deneyleri).
    Verilmezse train metninin son %10'u val olarak ayrılır (Seyfettin deneyleri).
    """

    def __init__(self, train_path: str, tokenizer, val_path: str | None = None,
                 val_ratio: float = 0.1):
        train_text = Path(train_path).read_text(encoding="utf-8")

        if val_path:
            val_text = Path(val_path).read_text(encoding="utf-8")
            train_ids = tokenizer.encode(train_text)
            val_ids = tokenizer.encode(val_text)
            self.val_chars_per_token = len(val_text) / len(val_ids)
        else:
            ids = tokenizer.encode(train_text)
            n = int(len(ids) * (1 - val_ratio))
            train_ids, val_ids = ids[:n], ids[n:]
            self.val_chars_per_token = len(train_text) / len(ids)

        self.train_data = torch.tensor(train_ids, dtype=torch.long)
        self.val_data = torch.tensor(val_ids, dtype=torch.long)

    def get_batch(self, split: str, batch_size: int, block_size: int, device: str):
        data = self.train_data if split == "train" else self.val_data
        ix = torch.randint(len(data) - block_size, (batch_size,))
        x = torch.stack([data[i : i + block_size] for i in ix])
        y = torch.stack([data[i + 1 : i + block_size + 1] for i in ix])
        return x.to(device), y.to(device)


if __name__ == "__main__":
    from src.tokenizer import CharTokenizer

    tok = CharTokenizer.load("data/vocab.json")
    ds = TextDataset("data/edebiyat.txt", tok)
    print(f"Train: {len(ds.train_data):,} token | Val: {len(ds.val_data):,} token")