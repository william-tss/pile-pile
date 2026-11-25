"""Checks for the bits-per-byte accounting of scripts/evaluate_loss_ita.py."""
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from evaluate_loss_ita import token_byte_lengths  # noqa: E402
from tokenizer_utils import load_fixed_nanochat_tokenizer  # noqa: E402


class ByteCountTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer, _ = load_fixed_nanochat_tokenizer(ROOT / "baselines/validation")
        cls.lengths = token_byte_lengths(cls.tokenizer)

    def test_token_bytes_add_up_to_the_text(self):
        for text in ("Perché è già così? Lì, più giù: caffè, città, università.",
                     "The capital of France is Paris.\n\nNew paragraph — with “quotes”.",
                     "Emoji 🌍 e simboli €, ½, ß, 東京."):
            ids = self.tokenizer.encode(text, add_special_tokens=False).ids
            self.assertEqual(int(self.lengths[ids].sum()), len(text.encode("utf-8")), text)

    def test_special_tokens_have_no_bytes(self):
        bos = self.tokenizer.token_to_id("<|bos|>")
        self.assertEqual(self.lengths[bos], 0)
        self.assertEqual(int((self.lengths == 0).sum()), 9)  # the 9 <|...|> special tokens


if __name__ == "__main__":
    unittest.main()
