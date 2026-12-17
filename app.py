from pathlib import Path

import gradio as gr
import torch
import torch.nn.functional as F

from src.bpe_tokenizer import BPETokenizer
from src.model import GPT, GPTConfig
from src.tokenizer import CharTokenizer

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

MODELS = {
    "Ömer Seyfettin (hikâye)": {
        "ckpt": "experiments/dropout03/best.pt",
        "tokenizer": CharTokenizer,
        "vocab": "data/vocab.json",
    },
    "Wikipedia (ansiklopedi)": {
        "ckpt": "experiments/wiki_bpe_20M/best.pt",
        "tokenizer": BPETokenizer,
        "vocab": "data/wiki/vocab_bpe.json",
    },
}

_cache = {}


def load(name: str):
    """Modeli ilk kullanımda yükler, sonra önbellekten döndürür."""
    if name not in _cache:
        spec = MODELS[name]
        ckpt = torch.load(spec["ckpt"], map_location=DEVICE, weights_only=True)
        model = GPT(GPTConfig(**ckpt["config"]))
        model.load_state_dict(ckpt["model"])
        model.to(DEVICE).eval()
        tok = spec["tokenizer"].load(spec["vocab"])
        _cache[name] = (model, tok)
    return _cache[name]


@torch.no_grad()
def generate_stream(prompt: str, model_name: str, length: int, temperature: float, seed: int):
    """Her yeni token'da o ana kadarki metni döndürür (akan yazı efekti)."""
    model, tok = load(model_name)
    if seed >= 0:
        torch.manual_seed(int(seed))

    ids = tok.encode(prompt) or tok.encode("\n")
    idx = torch.tensor([ids], dtype=torch.long, device=DEVICE)
    generated = []

    for _ in range(int(length)):
        idx_cond = idx[:, -model.cfg.block_size:]
        logits, _ = model(idx_cond)
        probs = F.softmax(logits[:, -1, :] / temperature, dim=-1)
        next_id = torch.multinomial(probs, num_samples=1)
        idx = torch.cat([idx, next_id], dim=1)
        generated.append(next_id.item())
        yield prompt + tok.decode(generated)


DESCRIPTION = """
# 🇹🇷 Mini-GPT-TR
Sıfırdan yazılmış küçük bir Türkçe dil modeli (~11M parametre). Bir başlangıç metni yaz, model devam ettirsin.

**Not:** Bu bir sohbet botu değil, bir *metin devam ettirici*. Sorulara cevap vermez; yazdığını bir metnin başlangıcı sayıp
eğitildiği üslupta devam ettirir. Kelimeler çoğu zaman doğru olur ama anlam bütünlüğü beklenmemeli.

[GitHub](https://github.com/ozlemharmanci/mini-gpt-tr)
"""

with gr.Blocks(title="Mini-GPT-TR") as demo:
    gr.Markdown(DESCRIPTION)

    with gr.Row():
        with gr.Column(scale=1):
            model_name = gr.Radio(list(MODELS), value=list(MODELS)[0], label="Model")
            prompt = gr.Textbox(label="Başlangıç metni", value="Derviş Hasan", lines=3)
            length = gr.Slider(50, 800, value=400, step=10, label="Uzunluk (token)")
            temperature = gr.Slider(0.1, 1.5, value=0.8, step=0.05,
                                    label="Temperature (düşük: tutarlı, yüksek: yaratıcı)")
            seed = gr.Number(value=-1, precision=0, label="Seed (-1 = rastgele)")
            button = gr.Button("Üret", variant="primary")
        with gr.Column(scale=2):
            output = gr.Textbox(label="Üretilen metin", lines=20)

    gr.Examples(
        examples=[
            ["Derviş Hasan birdenbire durdu.", "Ömer Seyfettin (hikâye)"],
            ["— Ne yapayım?", "Ömer Seyfettin (hikâye)"],
            ["İstanbul,", "Wikipedia (ansiklopedi)"],
            ["Osmanlı İmparatorluğu", "Wikipedia (ansiklopedi)"],
        ],
        inputs=[prompt, model_name],
    )

    button.click(generate_stream, [prompt, model_name, length, temperature, seed], output)

if __name__ == "__main__":
    demo.launch()