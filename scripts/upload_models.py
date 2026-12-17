from pathlib import Path

from huggingface_hub import HfApi

REPO_NAME = "mini-gpt-tr"

# Yerel dosya → repodaki yolu
FILES = {
    "experiments/dropout03/best.pt": "seyfettin-char/model.pt",
    "data/vocab.json": "seyfettin-char/vocab.json",
    "experiments/wiki_bpe_20M/best.pt": "wiki-bpe-20m/model.pt",
    "data/wiki/vocab_bpe.json": "wiki-bpe-20m/vocab_bpe.json",
}

MODEL_CARD = """---
language: tr
license: mit
pipeline_tag: text-generation
tags:
  - gpt
  - from-scratch
  - turkish
  - character-level
  - bpe
---

# Mini-GPT-TR

Sıfırdan PyTorch ile yazılmış, ~11M parametreli iki küçük Türkçe dil modeli.
Eğitim kodu, deneyler ve sonuçlar: https://github.com/ozlemharmanci/mini-gpt-tr

| Klasör | Veri | Tokenizer | Val loss (karakter başına) |
|---|---|---|---|
| `seyfettin-char/` | Ömer Seyfettin'in 64 hikâyesi (677 bin karakter) | Karakter (95) | 1.430 |
| `wiki-bpe-20m/` | Türkçe Wikipedia (20 milyon karakter) | BPE (512) | 1.199 |

## Mimari
Decoder-only Transformer: 6 katman, 6 attention head, 384 boyutlu gömme, 256 token bağlam.

## Kullanım
Modeller bu repodaki `src/model.py` ile yüklenir; ayrıntılar için GitHub reposuna bakın.
Bu modeller birer *metin devam ettiricidir*; sohbet ya da soru-cevap için eğitilmemiştir.

## Veri ve lisans
- Ömer Seyfettin metinleri: Vikikaynak (kamu malı)
- Türkçe Wikipedia: CC BY-SA 4.0 lisanslı içerik, `wikimedia/wikipedia` (20231101.tr) veri seti üzerinden
- Kod ve model ağırlıkları: MIT

## Kısıtlar
Küçük ölçekli eğitim amaçlı modellerdir. Üretilen metinler dil bilgisi açısından çoğunlukla doğru,
ancak anlam bütünlüğü ve olgusal doğruluk taşımaz. Wikipedia modelinin ürettiği "bilgiler" uydurmadır.
"""


def main():
    api = HfApi()
    user = api.whoami()["name"]
    repo_id = f"{user}/{REPO_NAME}"

    api.create_repo(repo_id, repo_type="model", exist_ok=True)

    for local, remote in FILES.items():
        if not Path(local).exists():
            raise FileNotFoundError(local)
        print(f"Yükleniyor: {local} → {remote}")
        api.upload_file(path_or_fileobj=local, path_in_repo=remote, repo_id=repo_id)

    api.upload_file(path_or_fileobj=MODEL_CARD.encode("utf-8"),
                    path_in_repo="README.md", repo_id=repo_id)
    print(f"\nTamamlandı: https://huggingface.co/{repo_id}")


if __name__ == "__main__":
    main()