import argparse
import csv
import json
import time
from dataclasses import asdict
from pathlib import Path

import torch

from src.data import TextDataset
from src.model import GPT, GPTConfig
from src.tokenizer import CharTokenizer


def parse_args():
    p = argparse.ArgumentParser(description="Mini-GPT eğitimi")
    p.add_argument("--name", type=str, required=True, help="Deney adı (klasör adı olur)")
    # Model
    p.add_argument("--n_layer", type=int, default=6)
    p.add_argument("--n_head", type=int, default=6)
    p.add_argument("--n_embd", type=int, default=384)
    p.add_argument("--block_size", type=int, default=256)
    p.add_argument("--dropout", type=float, default=0.2)
    # Eğitim
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--max_steps", type=int, default=5000)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--eval_interval", type=int, default=250)
    p.add_argument("--eval_iters", type=int, default=100)
    p.add_argument("--patience", type=int, default=6,
                   help="Val loss bu kadar ölçüm boyunca iyileşmezse dur (0 = kapalı)")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


@torch.no_grad()
def estimate_loss(model, ds, args, device):
    model.eval()
    out = {}
    for split in ["train", "val"]:
        losses = torch.zeros(args.eval_iters)
        for k in range(args.eval_iters):
            x, y = ds.get_batch(split, args.batch_size, args.block_size, device)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                _, loss = model(x, y)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    device = "cuda"

    out_dir = Path("experiments") / args.name
    out_dir.mkdir(parents=True, exist_ok=True)

    tok = CharTokenizer.load("data/vocab.json")
    ds = TextDataset("data/edebiyat.txt", tok)
    cfg = GPTConfig(
        vocab_size=tok.vocab_size,
        block_size=args.block_size,
        n_embd=args.n_embd,
        n_head=args.n_head,
        n_layer=args.n_layer,
        dropout=args.dropout,
    )
    model = GPT(cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    n_params = sum(p.numel() for p in model.parameters())

    print(f"Deney    : {args.name}")
    print(f"Parametre: {n_params / 1e6:.2f} M")
    print(f"Config   : {asdict(cfg)}\n")

    log_file = open(out_dir / "log.csv", "w", newline="", encoding="utf-8")
    writer = csv.writer(log_file)
    writer.writerow(["step", "train_loss", "val_loss"])

    best_val, best_step = float("inf"), 0
    evals_without_improvement = 0
    t0 = time.time()

    for step in range(args.max_steps + 1):
        if step % args.eval_interval == 0:
            losses = estimate_loss(model, ds, args, device)
            writer.writerow([step, losses["train"], losses["val"]])
            log_file.flush()

            mark = ""
            if losses["val"] < best_val:
                best_val, best_step = losses["val"], step
                evals_without_improvement = 0
                torch.save({
                    "model": model.state_dict(),
                    "config": asdict(cfg),
                    "step": step,
                    "val_loss": best_val,
                }, out_dir / "best.pt")
                mark = "  ✓ kaydedildi"
            else:
                evals_without_improvement += 1

            print(f"adım {step:5d} | train {losses['train']:.3f} | "
                  f"val {losses['val']:.3f} | {(time.time() - t0) / 60:.1f} dk{mark}")

            if args.patience and evals_without_improvement >= args.patience:
                print(f"\nErken durdurma: {args.patience} ölçümdür val loss iyileşmedi.")
                break

        if step == args.max_steps:
            break

        x, y = ds.get_batch("train", args.batch_size, args.block_size, device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    log_file.close()

    summary = {
        "name": args.name,
        "params_M": round(n_params / 1e6, 2),
        "best_val_loss": round(best_val, 4),
        "best_step": best_step,
        "last_step": step,
        "minutes": round((time.time() - t0) / 60, 1),
        "args": vars(args),
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nEn iyi val loss: {best_val:.3f} (adım {best_step})")
    print(f"Özet: {out_dir / 'summary.json'}")


if __name__ == "__main__":
    main()