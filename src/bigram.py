import torch
import torch.nn as nn
import torch.nn.functional as F

from src.data import TextDataset
from src.tokenizer import CharTokenizer


class BigramModel(nn.Module):
    def __init__(self, vocab_size: int):
        super().__init__()
        # Her karakter için, sıradaki karakterin olasılık tablosu
        self.table = nn.Embedding(vocab_size, vocab_size)

    def forward(self, idx, targets=None):
        logits = self.table(idx)  # (B, T, vocab_size)

        loss = None
        if targets is not None:
            B, T, C = logits.shape
            loss = F.cross_entropy(logits.view(B * T, C), targets.view(B * T))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens: int):
        for _ in range(max_new_tokens):
            logits, _ = self(idx)
            probs = F.softmax(logits[:, -1, :], dim=-1)  # sadece son adım
            next_id = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, next_id], dim=1)
        return idx


@torch.no_grad()
def estimate_loss(model, ds, batch_size, block_size, device, iters=100):
    model.eval()
    out = {}
    for split in ["train", "val"]:
        losses = torch.zeros(iters)
        for k in range(iters):
            x, y = ds.get_batch(split, batch_size, block_size, device)
            _, loss = model(x, y)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out


if __name__ == "__main__":
    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    tok = CharTokenizer.load("data/vocab.json")
    ds = TextDataset("data/edebiyat.txt", tok)
    model = BigramModel(tok.vocab_size).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)

    batch_size, block_size, max_steps = 32, 8, 5000

    for step in range(max_steps + 1):
        if step % 1000 == 0:
            losses = estimate_loss(model, ds, batch_size, block_size, device)
            print(f"adım {step:5d} | train {losses['train']:.3f} | val {losses['val']:.3f}")

        x, y = ds.get_batch("train", batch_size, block_size, device)
        _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    # Metin üret: satır sonu karakteriyle başla
    start = torch.tensor([[tok.stoi["\n"]]], device=device)
    out = model.generate(start, max_new_tokens=400)
    print("\n" + "=" * 60)
    print(tok.decode(out[0].tolist()))