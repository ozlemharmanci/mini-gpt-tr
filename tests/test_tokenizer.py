from src.tokenizer import CharTokenizer


def test_roundtrip():
    text = "Kaşağı'yı okudun mu?\n— Evet."
    tok = CharTokenizer.from_text(text)
    assert tok.decode(tok.encode(text)) == text


def test_unknown_chars_are_skipped():
    tok = CharTokenizer.from_text("merhaba")
    assert tok.decode(tok.encode("merhaba 😊")) == "merhaba"


def test_save_load(tmp_path):
    tok = CharTokenizer.from_text("çğıöşü ÇĞİÖŞÜ")
    path = tmp_path / "vocab.json"
    tok.save(path)
    loaded = CharTokenizer.load(path)
    assert loaded.chars == tok.chars
    assert loaded.encode("ığ") == tok.encode("ığ")