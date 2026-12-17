import re
import time
from pathlib import Path

import requests
from bs4 import BeautifulSoup

from src.text_utils import normalize_chars, normalize_whitespace

API_URL = "https://tr.wikisource.org/w/api.php"
HEADERS = {
    "User-Agent": "mini-gpt-tr/0.1 (https://github.com/ozlemharmanci/mini-gpt-tr)"
}

RAW_DIR = Path("data/raw")
OUTPUT_FILE = Path("data/edebiyat.txt")
DELAY_SECONDS = 1.0

# Bu başlıklardan sonrası hikâyeye ait değil
STOP_HEADINGS = {"dipnotlar", "notlar", "kaynakça", "kaynaklar"}


# 1. İNDİRME 

def get_story_titles(author_page: str, section: int) -> list[str]:
    """Yazar sayfasındaki belirtilen bölümden mevcut hikâye başlıklarını döndürür."""
    params = {
        "action": "parse",
        "page": author_page,
        "prop": "links",
        "section": section,
        "format": "json",
        "formatversion": 2,
    }
    response = requests.get(API_URL, params=params, headers=HEADERS)
    response.raise_for_status()
    links = response.json()["parse"]["links"]
    return [l["title"] for l in links if l["ns"] == 0 and l["exists"]]


def fetch_story_html(title: str) -> str:
    """Bir hikâye sayfasının HTML içeriğini döndürür."""
    params = {
        "action": "parse",
        "page": title,
        "prop": "text",
        "redirects": 1,
        "format": "json",
        "formatversion": 2,
    }
    response = requests.get(API_URL, params=params, headers=HEADERS)
    response.raise_for_status()
    return response.json()["parse"]["text"]


def safe_filename(title: str) -> str:
    """Başlığı Windows'ta geçerli bir dosya adına çevirir."""
    name = re.sub(r'[<>:"/\\|?*]', "", title)
    return name.strip(" .")


def download_all(titles: list[str]) -> None:
    """Ham HTML'leri data/raw klasörüne kaydeder. Var olanları atlar."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for i, title in enumerate(titles, start=1):
        path = RAW_DIR / (safe_filename(title) + ".html")
        if path.exists():
            print(f"[{i}/{len(titles)}] Atlandı: {title}")
            continue
        try:
            html = fetch_story_html(title)
            path.write_text(html, encoding="utf-8")
            print(f"[{i}/{len(titles)}] İndirildi: {title}")
        except Exception as e:
            print(f"[{i}/{len(titles)}] HATA: {title} -> {e}")
        time.sleep(DELAY_SECONDS)


# 2. TEMİZLEME 

def remove_after_stop_heading(soup: BeautifulSoup) -> None:
    """Dipnotlar/Kaynakça başlığını ve ondan sonraki her şeyi siler."""
    for h in soup.find_all(["h2", "h3", "h4"]):
        if h.get_text(strip=True).rstrip(":").lower() in STOP_HEADINGS:
            parent = h.parent
            node = parent if "mw-heading" in (parent.get("class") or []) else h
            for sibling in list(node.find_next_siblings()):
                sibling.decompose()
            node.decompose()
            return


def clean_html(html: str) -> str:
    """HTML'den düz hikâye metnini çıkarır."""
    soup = BeautifulSoup(html, "html.parser")
    remove_after_stop_heading(soup)
    for tag in soup.select("table, style, script, sup.reference, .reference, "
                           "ol.references, .mw-references-wrap, .noprint, "
                           ".mw-editsection"):
        tag.decompose()
    return soup.get_text("\n")


def normalize(text: str) -> str:
    text = normalize_chars(text)
    lines = [l for l in text.splitlines() if l.strip().lower() != "sayfa başı"]
    return normalize_whitespace("\n".join(lines))


def build_corpus() -> None:
    """Ham HTML'leri temizleyip tek eğitim dosyasında birleştirir."""
    files = sorted(RAW_DIR.glob("*.html"))
    stories = [normalize(clean_html(f.read_text(encoding="utf-8"))) for f in files]
    stories = [s for s in stories if s]

    corpus = "\n\n\n".join(stories)
    OUTPUT_FILE.write_text(corpus, encoding="utf-8")

    print("=" * 60)
    print(f"Hikâye sayısı   : {len(stories)}")
    print(f"Toplam karakter : {len(corpus):,}")
    print(f"Farklı karakter : {len(set(corpus))}")
    print(f"Kaydedildi      : {OUTPUT_FILE}")


if __name__ == "__main__":
    titles = get_story_titles("Kişi:Ömer Seyfettin", section=1)
    print(f"{len(titles)} hikâye bulundu.\n")
    download_all(titles)
    build_corpus()