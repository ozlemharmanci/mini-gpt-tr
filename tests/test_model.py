import math

import torch

from src.model import GPT, GPTConfig

CFG = GPTConfig(vocab_size=20, block_size=32, n_embd=32, n_head=4, n_layer=2, dropout=0.0)


def test_output_shape():
    model = GPT(CFG)
    x = torch.randint(CFG.vocab_size, (2, 16))
    logits, loss = model(x)
    assert logits.shape == (2, 16, CFG.vocab_size)
    assert loss is None


def test_initial_loss_near_uniform():
    torch.manual_seed(0)
    model = GPT(CFG)
    x = torch.randint(CFG.vocab_size, (8, 32))
    y = torch.randint(CFG.vocab_size, (8, 32))
    _, loss = model(x, y)
    assert abs(loss.item() - math.log(CFG.vocab_size)) < 0.3


def test_causal_mask():
    """Gelecekteki token'lar geçmişteki tahminleri etkilememeli."""
    torch.manual_seed(0)
    model = GPT(CFG).eval()
    x1 = torch.randint(CFG.vocab_size, (1, 16))
    x2 = x1.clone()
    x2[0, 10:] = torch.randint(CFG.vocab_size, (6,))   # sadece 10. pozisyondan sonrasını değiştir
    with torch.no_grad():
        l1, _ = model(x1)
        l2, _ = model(x2)
    assert torch.allclose(l1[:, :10], l2[:, :10], atol=1e-5)


def test_generate_length():
    model = GPT(CFG).eval()
    start = torch.zeros((1, 1), dtype=torch.long)
    out = model.generate(start, max_new_tokens=50)   # block_size'tan uzun
    assert out.shape == (1, 51)