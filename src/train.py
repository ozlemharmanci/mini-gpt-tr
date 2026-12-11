import csv
import time
from dataclasses import asdict
from pathlib import Path

import torch

from src.data import TextDataset
from src.model import GPT, GPTConfig
from src.tokenizer import CharTokenizer

# ---------- Ayarlar ----------
BATCH_SIZE = 64
MAX_STEPS = 5000
EVAL_INTERVAL = 250
EVAL_ITERS = 100
LEARNING_RATE = 3e-4
CKPT_DIR = Path("checkpoints")


@torch.no_grad()
def estimate_loss(model, ds, cfg, device):
    model.eval()
    out = {}
    for split in ["train", "val"]:
        losses = torch.zeros(EVAL_ITERS)
        for k in range(EVAL_ITERS):
            x, y = ds.get_batch(split, BATCH_SIZE, cfg.block_size, device)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                _, loss = model(x, y)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out


def main():
    torch.manual_seed(42)
    device = "cuda"
    CKPT_DIR.mkdir(exist_ok=True)

    tok = CharTokenizer.load("data/vocab.json")
    ds = TextDataset("data/edebiyat.txt", tok)
    cfg = GPTConfig(vocab_size=tok.vocab_size)
    model = GPT(cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)

    print(f"Parametre: {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M")
    print(f"Cihaz    : {torch.cuda.get_device_name(0)}\n")

    log_file = open(CKPT_DIR / "log.csv", "w", newline="", encoding="utf-8")
    writer = csv.writer(log_file)
    writer.writerow(["step", "train_loss", "val_loss"])

    best_val = float("inf")
    t0 = time.time()

    for step in range(MAX_STEPS + 1):
        if step % EVAL_INTERVAL == 0:
            losses = estimate_loss(model, ds, cfg, device)
            writer.writerow([step, losses["train"], losses["val"]])
            log_file.flush()

            mark = ""
            if losses["val"] < best_val:
                best_val = losses["val"]
                torch.save({
                    "model": model.state_dict(),
                    "config": asdict(cfg),
                    "step": step,
                    "val_loss": best_val,
                }, CKPT_DIR / "best.pt")
                mark = "  ✓ kaydedildi"

            elapsed = time.time() - t0
            print(f"adım {step:5d} | train {losses['train']:.3f} | "
                  f"val {losses['val']:.3f} | {elapsed / 60:.1f} dk{mark}")

        if step == MAX_STEPS:
            break

        x, y = ds.get_batch("train", BATCH_SIZE, cfg.block_size, device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    log_file.close()
    print(f"\nEn iyi val loss: {best_val:.3f}")

    # En iyi modelle örnek metin üret
    ckpt = torch.load(CKPT_DIR / "best.pt", weights_only=True)
    model.load_state_dict(ckpt["model"])
    model.eval()
    start = torch.tensor([[tok.stoi["—"]]], device=device)
    out = model.generate(start, max_new_tokens=500, temperature=0.8)
    print("\n" + "=" * 60)
    print(tok.decode(out[0].tolist()))


if __name__ == "__main__":
    main()