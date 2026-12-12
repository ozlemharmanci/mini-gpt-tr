import argparse

import torch

from src.model import GPT, GPTConfig
from src.tokenizer import CharTokenizer


def load_model(ckpt_path: str, device: str) -> GPT:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)

    # 1. Sözlüğü config nesnesine çevir: GPTConfig(vocab_size=95, block_size=256, ...)
    cfg = GPTConfig(**ckpt["config"])

    # 2-3. Aynı mimariyi kur ve eğitilmiş ağırlıkları yükle
    model = GPT(cfg)
    model.load_state_dict(ckpt["model"])

    # 4. Cihaza taşı ve değerlendirme moduna al (dropout kapanır)
    model.to(device)
    model.eval()

    print(f"Model yüklendi: adım {ckpt['step']}, val loss {ckpt['val_loss']:.3f}")
    return model


def main():
    parser = argparse.ArgumentParser(description="Mini-GPT ile Türkçe metin üret")
    parser.add_argument("--prompt", type=str, default="\n", help="Başlangıç metni")
    parser.add_argument("--length", type=int, default=500, help="Üretilecek karakter sayısı")
    parser.add_argument("--temperature", type=float, default=0.8, help="Yaratıcılık (0.1-1.5)")
    parser.add_argument("--ckpt", type=str, default="experiments/baseline/best.pt")
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    if args.seed is not None:
        torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    tok = CharTokenizer.load("data/vocab.json")
    model = load_model(args.ckpt, device)

    # 5. Metni sayılara çevir; [ ] ile sarmak batch boyutunu (1) ekler → (1, T)
    ids = tok.encode(args.prompt)
    if not ids:
        ids = tok.encode("\n")  # prompt tamamen bilinmeyen karakterlerdense
    idx = torch.tensor([ids], dtype=torch.long, device=device)

    # 6. Üret
    out = model.generate(idx, max_new_tokens=args.length, temperature=args.temperature)

    # 7. (1, T) tensör → ilk satır → Python listesi → metin
    print("\n" + "=" * 60)
    print(tok.decode(out[0].tolist()))


if __name__ == "__main__":
    main()