import shutil
from pathlib import Path

from huggingface_hub import HfApi

DIST = Path("dist/space")
SPACE_NAME = "mini-gpt-tr"

README = """---
title: Mini-GPT-TR
emoji: 📜
colorFrom: red
colorTo: yellow
sdk: static
app_file: index.html
pinned: false
license: mit
short_description: Tarayıcıda çalışan, sıfırdan yazılmış Türkçe GPT
---

Sıfırdan yazılmış ~11M parametreli Türkçe dil modeli. Model ONNX Runtime Web ile
tamamen tarayıcıda çalışır.

- Kod ve deneyler: https://github.com/ozlemharmanci/mini-gpt-tr
- Model ağırlıkları: https://huggingface.co/ozlemharmanci/mini-gpt-tr
"""


def build():
    if DIST.exists():
        shutil.rmtree(DIST)
    shutil.copytree("web", DIST)
    (DIST / "README.md").write_text(README, encoding="utf-8")
    print(f"Hazırlandı: {DIST} → {[p.name for p in DIST.iterdir()]}")


def upload():
    api = HfApi()
    repo_id = f"{api.whoami()['name']}/{SPACE_NAME}"
    api.create_repo(repo_id, repo_type="space", space_sdk="static", exist_ok=True)
    api.upload_folder(folder_path=str(DIST), repo_id=repo_id, repo_type="space",
                      commit_message="Tarayıcı demosu")
    print(f"\nYayında: https://huggingface.co/spaces/{repo_id}")


if __name__ == "__main__":
    build()
    upload()