from src.bpe_tokenizer import BPETokenizer, merge

TEXT = "geliyorum geliyorsun geliyor gelmiyorum gelecekler " * 20


def test_merge_basic():
    assert merge((1, 2, 3, 1, 2), (1, 2), 99) == (99, 3, 99)


def test_merge_overlapping_pairs():
    assert merge((1, 1, 1), (1, 1), 7) == (7, 1)


def test_roundtrip():
    tok = BPETokenizer.train(TEXT, vocab_size=40, verbose=False)
    assert tok.decode(tok.encode(TEXT)) == TEXT


def test_compresses():
    tok = BPETokenizer.train(TEXT, vocab_size=40, verbose=False)
    assert len(tok.encode(TEXT)) < len(TEXT)


def test_save_load(tmp_path):
    tok = BPETokenizer.train(TEXT, vocab_size=40, verbose=False)
    path = tmp_path / "bpe.json"
    tok.save(path)
    loaded = BPETokenizer.load(path)
    assert loaded.encode(TEXT) == tok.encode(TEXT)