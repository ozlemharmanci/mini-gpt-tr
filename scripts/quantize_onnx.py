import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from huggingface_hub import HfApi
from onnxruntime.quantization import QuantType, quantize_dynamic
from onnxruntime.quantization.shape_inference import quant_pre_process

from src.bpe_tokenizer import BPETokenizer
from src.data import TextDataset
from src.tokenizer import CharTokenizer

ONNX_DIR = Path("dist/onnx")
BLOCK = 256
N_EVAL = 40              # değerlendirilecek rastgele pencere sayısı
MAX_LOSS_INCREASE = 0.02  # %2'den fazla kayıp varsa yükleme

MODELS = {
    "seyfettin-char": dict(tok=CharTokenizer, vocab="data/vocab.json",
                           train="data/edebiyat.txt", val=None),
    "wiki-bpe-20m": dict(tok=BPETokenizer, vocab="data/wiki/vocab_bpe.json",
                         train="data/wiki/train_1M.txt", val="data/wiki/val.txt"),
}


def eval_loss(sess, val, n=N_EVAL):
    """Val setinden rastgele pencerelerde ortalama cross-entropy (token başına)."""
    rng = np.random.default_rng(0)                   # her iki model aynı pencerelerle ölçülsün
    starts = rng.integers(0, len(val) - BLOCK - 1, n)
    losses = []
    for s in starts:
        x = val[s : s + BLOCK][None]
        y = val[s + 1 : s + BLOCK + 1]
        logits = sess.run(None, {"idx": x})[0][0]   # (T, V)
        logits = logits - logits.max(-1, keepdims=True)
        log_probs = logits - np.log(np.exp(logits).sum(-1, keepdims=True))
        losses.append(-log_probs[np.arange(BLOCK), y].mean())
    return float(np.mean(losses))


def speed_ms(sess):
    x = np.zeros((1, BLOCK), dtype=np.int64)
    for _ in range(3):
        sess.run(None, {"idx": x})
    t0 = time.time()
    for _ in range(20):
        sess.run(None, {"idx": x})
    return (time.time() - t0) / 20 * 1000


def quantize(name):
    fp32 = ONNX_DIR / f"{name}.onnx"
    pre = ONNX_DIR / f"{name}.pre.onnx"
    int8 = ONNX_DIR / f"{name}.int8.onnx"

    # Ön işlem: şekil çıkarımı ve graf sadeleştirme (quantization'ı daha güvenilir yapar)
    try:
        quant_pre_process(str(fp32), str(pre))
        source = pre
    except Exception as e:
        print(f"[{name}] Ön işlem atlandı: {e}")
        source = fp32

    quantize_dynamic(str(source), str(int8), weight_type=QuantType.QInt8)
    return fp32, int8


def main():
    api = HfApi()
    repo_id = f"{api.whoami()['name']}/mini-gpt-tr"
    print(f"{'Model':16} {'Sürüm':6} {'Boyut':>9} {'Loss/kar.':>10} {'Hız':>8}")

    for name, spec in MODELS.items():
        fp32, int8 = quantize(name)

        tok = spec["tok"].load(spec["vocab"])
        ds = TextDataset(spec["train"], tok, val_path=spec["val"])
        val = ds.val_data.numpy()
        cpt = ds.val_chars_per_token

        results = {}
        for label, path in [("fp32", fp32), ("int8", int8)]:
            sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
            loss = eval_loss(sess, val) / cpt
            ms = speed_ms(sess)
            mb = path.stat().st_size / 1e6
            results[label] = loss
            print(f"{name:16} {label:6} {mb:7.1f} MB {loss:10.4f} {ms:6.0f} ms")

        increase = results["int8"] / results["fp32"] - 1
        print(f"{name:16} → int8 kalite kaybı: {increase:+.2%}")

        if increase <= MAX_LOSS_INCREASE:
            api.upload_file(path_or_fileobj=str(int8), path_in_repo=f"{name}/model.int8.onnx",
                            repo_id=repo_id)
            print(f"{name:16} → yüklendi: {name}/model.int8.onnx\n")
        else:
            print(f"{name:16} → kayıp çok yüksek, yüklenmedi\n")


if __name__ == "__main__":
    main()