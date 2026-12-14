import argparse

import torch

from src.bpe_tokenizer import BPETokenizer
from src.model import GPT, GPTConfig
from src.tokenizer import CharTokenizer

TOKENIZERS = {
    "char": (CharTokenizer, "data/vocab.json"),
    "bpe": (BPETokenizer, "data/bpe_vocab.json"),
}


def load_model(ckpt_path: str, device: str):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)

    cfg = GPTConfig(**ckpt["config"])
    model = GPT(cfg)
    model.load_state_dict(ckpt["model"])
    model.to(device)
    model.eval()

    # Eski checkpoint'lerde tokenizer bilgisi yok; onlar karakter seviyesi
    tok_name = ckpt.get("tokenizer", "char")
    cls, path = TOKENIZERS[tok_name]
    tok = cls.load(path)

    print(f"Model yüklendi: {tok_name} tokenizer, adım {ckpt['step']}, val loss {ckpt['val_loss']:.3f}")
    return model, tok


def main():
    parser = argparse.ArgumentParser(description="Mini-GPT ile Türkçe metin üret")
    parser.add_argument("--prompt", type=str, default="\n", help="Başlangıç metni")
    parser.add_argument("--length", type=int, default=500, help="Üretilecek token sayısı")
    parser.add_argument("--temperature", type=float, default=0.8, help="Yaratıcılık (0.1-1.5)")
    parser.add_argument("--ckpt", type=str, default="experiments/dropout03/best.pt")
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    if args.seed is not None:
        torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model, tok = load_model(args.ckpt, device)

    ids = tok.encode(args.prompt) or tok.encode("\n")
    idx = torch.tensor([ids], dtype=torch.long, device=device)

    out = model.generate(idx, max_new_tokens=args.length, temperature=args.temperature)

    print("\n" + "=" * 60)
    print(tok.decode(out[0].tolist()))


if __name__ == "__main__":
    main()