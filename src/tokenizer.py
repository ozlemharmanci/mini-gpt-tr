import json
from pathlib import Path


class CharTokenizer:
    """Her karakteri bir token sayan basit tokenizer."""

    def __init__(self, chars: list[str]):
        self.chars = sorted(chars)
        self.stoi = {ch: i for i, ch in enumerate(self.chars)}  # string → int
        self.itos = {i: ch for i, ch in enumerate(self.chars)}  # int → string

    @classmethod
    def from_text(cls, text: str) -> "CharTokenizer":
        """Metindeki benzersiz karakterlerden sözlük oluşturur."""
        return cls(list(set(text)))

    @property
    def vocab_size(self) -> int:
        return len(self.chars)

    def encode(self, text: str) -> list[int]:
        # Sözlükte olmayan karakterleri atla (ör. emoji)
        return [self.stoi[ch] for ch in text if ch in self.stoi]

    def decode(self, ids: list[int]) -> str:
        return "".join(self.itos[i] for i in ids)
    
    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.chars, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "CharTokenizer":
        chars = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(chars)


if __name__ == "__main__":
    text = Path("data/edebiyat.txt").read_text(encoding="utf-8")
    tok = CharTokenizer.from_text(text)

    print(f"Sözlük boyutu: {tok.vocab_size}")
    print(f"Sözlük: {''.join(tok.chars)!r}\n")

    sample = "Kaşağı'yı okudun mu?"
    ids = tok.encode(sample)
    print(f"Metin  : {sample}")
    print(f"Encode : {ids}")
    print(f"Decode : {tok.decode(ids)}\n")

    # Tüm metin kayıpsız geri dönüyor mu?
    assert tok.decode(tok.encode(text)) == text
    print("✓ Tüm metin encode → decode sonrası birebir aynı.")

    tok.save("data/vocab.json")
    print("✓ Sözlük kaydedildi: data/vocab.json")