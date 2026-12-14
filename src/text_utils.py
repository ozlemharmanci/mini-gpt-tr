import re

# Aynı işi gören karakterleri tek biçime indir
CHAR_MAP = {
    "“": '"', "”": '"', "«": '"', "»": '"', "„": '"',
    "’": "'", "‘": "'", "´": "'", "`": "'",
    "…": "...",
    "\xa0": " ",   # bölünmez boşluk
    "\xad": "",    # yumuşak tire
    "\u200b": "",  # sıfır genişlikli boşluk
    "🙝": "", "🙟": "",
    "↑": "",
}


def normalize_chars(text: str) -> str:
    for old, new in CHAR_MAP.items():
        text = text.replace(old, new)
    return text


def normalize_whitespace(text: str) -> str:
    lines = [re.sub(r"[ \t]{2,}", " ", line).strip() for line in text.splitlines()]
    text = "\n".join(lines)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()