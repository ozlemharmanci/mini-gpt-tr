import torch

from src.data import TextDataset
from src.tokenizer import CharTokenizer


def test_targets_are_shifted_by_one(tmp_path):
    text = "abcdefghijklmnopqrstuvwxyz" * 10
    path = tmp_path / "train.txt"
    path.write_text(text, encoding="utf-8")

    tok = CharTokenizer.from_text(text)
    ds = TextDataset(str(path), tok)
    x, y = ds.get_batch("train", batch_size=4, block_size=8, device="cpu")

    assert x.shape == y.shape == (4, 8)
    assert torch.equal(x[:, 1:], y[:, :-1])


def test_separate_val_file(tmp_path):
    train, val = tmp_path / "train.txt", tmp_path / "val.txt"
    train.write_text("aaaa bbbb " * 20, encoding="utf-8")
    val.write_text("bbbb aaaa " * 5, encoding="utf-8")

    tok = CharTokenizer.from_text("ab ")
    ds = TextDataset(str(train), tok, val_path=str(val))
    assert len(ds.train_data) == 200
    assert len(ds.val_data) == 50