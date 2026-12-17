import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from huggingface_hub import HfApi

from src.model import GPT, GPTConfig

MODELS = {
    "seyfettin-char": "experiments/dropout03/best.pt",
    "wiki-bpe-20m": "experiments/wiki_bpe_20M/best.pt",
}
OUT = Path("dist/onnx")


class LogitsOnly(torch.nn.Module):
    """ONNX'e sadece logits çıktısını aktarmak için sarmalayıcı (loss gerekmiyor)."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, idx):
        logits, _ = self.model(idx)
        return logits


def load_model(ckpt_path):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    cfg = GPTConfig(**ckpt["config"])
    model = GPT(cfg)
    model.load_state_dict(ckpt["model"])
    return model.eval(), cfg


def export(name, ckpt_path) -> Path:
    model, cfg = load_model(ckpt_path)
    wrapper = LogitsOnly(model).eval()
    dummy = torch.zeros((1, cfg.block_size), dtype=torch.long)

    path = OUT / f"{name}.onnx"
    torch.onnx.export(
        wrapper, (dummy,), str(path),
        input_names=["idx"], output_names=["logits"],
        dynamo=True, external_data=False,
    )
    print(f"\n[{name}] Dışa aktarıldı: {path} ({path.stat().st_size / 1e6:.1f} MB)")
    verify(name, model, cfg, path)
    return path


@torch.no_grad()
def verify(name, model, cfg, path):
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    T, V = cfg.block_size, cfg.vocab_size

    # Test 1: PyTorch ve ONNX aynı çıktıyı veriyor mu?
    idx = torch.randint(V, (1, T))
    pt = model(idx)[0].numpy()
    ox = sess.run(None, {"idx": idx.numpy()})[0]
    diff = np.abs(pt - ox).max()
    print(f"[{name}] PyTorch–ONNX en büyük fark: {diff:.2e}")
    assert diff < 1e-3, "ONNX çıktısı PyTorch'tan farklı!"

    # Test 2: Sağdan doldurma hilesi doğru mu?
    L = 10
    short = torch.randint(V, (1, L))
    pt_short = model(short)[0][0, L - 1].numpy()                  # gerçek kısa dizi
    padded = torch.zeros((1, T), dtype=torch.long)
    padded[0, :L] = short[0]
    ox_padded = sess.run(None, {"idx": padded.numpy()})[0][0, L - 1]   # dolgulu dizi
    diff2 = np.abs(pt_short - ox_padded).max()
    print(f"[{name}] Sağdan doldurma farkı: {diff2:.2e}")
    assert diff2 < 1e-3, "Dolgu tahmini etkiliyor!"

    # Hız ölçümü (tarayıcıda bunun 2-4 katı sürmesini bekliyoruz)
    for _ in range(3):
        sess.run(None, {"idx": padded.numpy()})
    t0 = time.time()
    n = 20
    for _ in range(n):
        sess.run(None, {"idx": padded.numpy()})
    print(f"[{name}] Token başına süre (ONNX, CPU): {(time.time() - t0) / n * 1000:.0f} ms")


def upload(paths):
    api = HfApi()
    repo_id = f"{api.whoami()['name']}/mini-gpt-tr"
    for name, path in paths.items():
        api.upload_file(path_or_fileobj=str(path), path_in_repo=f"{name}/model.onnx", repo_id=repo_id)
        print(f"Yüklendi: {repo_id}/{name}/model.onnx")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    paths = {name: export(name, ckpt) for name, ckpt in MODELS.items()}
    upload(paths)