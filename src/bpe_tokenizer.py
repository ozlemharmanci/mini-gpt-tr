import json
import re
from collections import Counter
from pathlib import Path

# Kelimeyi önündeki boşlukla birlikte al: " geliyorum", " dedi", "\n\n"
PRETOKENIZE = re.compile(r" ?\S+|\s+")


def merge(ids: tuple, pair: tuple, new_id: int) -> tuple:
    out, i = [], 0
    while i < len(ids):
        if i < len(ids) - 1 and (ids[i], ids[i + 1]) == pair:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return tuple(out)


class BPETokenizer:
    def __init__(self, chars: list[str], merges: list[tuple[int, int]]):
        self.chars = chars
        self.merges = merges
        # Her merge'ün önceliği (önce öğrenilen önce uygulanır)
        self.merge_rank = {tuple(p): i for i, p in enumerate(merges)}

        # id → metin parçası
        self.vocab = {i: ch for i, ch in enumerate(chars)}
        for i, (a, b) in enumerate(merges):
            self.vocab[len(chars) + i] = self.vocab[a] + self.vocab[b]

        self.stoi = {ch: i for i, ch in enumerate(chars)}
        self._cache: dict[str, list[int]] = {}

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    # ---------- Eğitim ----------
    @classmethod
    def train(cls, text: str, vocab_size: int, verbose: bool = True) -> "BPETokenizer":
        chars = sorted(set(text))
        stoi = {ch: i for i, ch in enumerate(chars)}

        # Her benzersiz kelimeyi karakter id'lerine çevir, kaç kez geçtiğini say
        word_freqs = Counter(PRETOKENIZE.findall(text))
        words = {tuple(stoi[c] for c in w): f for w, f in word_freqs.items()}

        merges = []
        num_merges = vocab_size - len(chars)
        tmp_vocab = {i: ch for i, ch in enumerate(chars)}

        for k in range(num_merges):
            # Tüm kelimelerdeki çiftleri, kelime frekansıyla ağırlıklandırarak say
            stats = Counter()
            for w, f in words.items():
                for pair in zip(w, w[1:]):
                    stats[pair] += f
            if not stats:
                break

            best = max(stats, key=stats.get)
            new_id = len(chars) + k
            merges.append(best)
            tmp_vocab[new_id] = tmp_vocab[best[0]] + tmp_vocab[best[1]]

            # Sadece bu çifti içeren kelimeleri güncelle
            words = {merge(w, best, new_id) if len(w) > 1 else w: f
                     for w, f in words.items()}

            if verbose and (k < 20 or (k + 1) % 50 == 0):
                print(f"merge {k + 1:4d}: {tmp_vocab[best[0]]!r} + {tmp_vocab[best[1]]!r}"
                      f" → {tmp_vocab[new_id]!r}  ({stats[best]} kez)")

        return cls(chars, merges)

    # ---------- Kullanım ----------
    def _encode_word(self, word: str) -> list[int]:
        if word in self._cache:
            return self._cache[word]
        ids = tuple(self.stoi[c] for c in word if c in self.stoi)
        while len(ids) >= 2:
            # Öğrenilme sırası en erken olan çifti bul
            pair = min(zip(ids, ids[1:]), key=lambda p: self.merge_rank.get(p, float("inf")))
            if pair not in self.merge_rank:
                break
            ids = merge(ids, pair, len(self.chars) + self.merge_rank[pair])
        self._cache[word] = list(ids)
        return self._cache[word]

    def encode(self, text: str) -> list[int]:
        ids = []
        for word in PRETOKENIZE.findall(text):
            ids.extend(self._encode_word(word))
        return ids

    def decode(self, ids: list[int]) -> str:
        return "".join(self.vocab[i] for i in ids)

    def save(self, path) -> None:
        data = {"chars": self.chars, "merges": [list(p) for p in self.merges]}
        Path(path).write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path) -> "BPETokenizer":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(data["chars"], [tuple(p) for p in data["merges"]])


if __name__ == "__main__":
    import time

    text = Path("data/edebiyat.txt").read_text(encoding="utf-8")

    t0 = time.time()
    tok = BPETokenizer.train(text, vocab_size=512)
    print(f"\nEğitim süresi: {time.time() - t0:.1f} sn")
    print(f"Sözlük boyutu: {tok.vocab_size}")

    ids = tok.encode(text)
    print(f"\nKarakter sayısı: {len(text):,}")
    print(f"BPE token sayısı: {len(ids):,}")
    print(f"Sıkıştırma oranı: {len(text) / len(ids):.2f} karakter/token")

    assert tok.decode(ids) == text
    print("✓ encode → decode kayıpsız")

    for word in ["geliyorum", "söyleyeceğiz", "gelemeyeceklermiş", "Derviş Hasan"]:
        parts = [tok.decode([i]) for i in tok.encode(word)]
        print(f"{word:20} → {parts}")

    tok.save("data/bpe_vocab.json")
    print("\n✓ Kaydedildi: data/bpe_vocab.json")