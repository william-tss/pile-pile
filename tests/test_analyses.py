"""Checks for the planned analyses: token categories and weight-change groups."""
from dataclasses import asdict
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))
from analyze_token_loss import token_bytes, token_categories, word_categories  # noqa: E402
from analyze_weight_change import group_of  # noqa: E402
from model import MiniPLE, MiniPLEConfig  # noqa: E402
from test_init_weights import tiny_model  # noqa: E402
from tokenizer_utils import load_fixed_nanochat_tokenizer  # noqa: E402


class TokenCategoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer, _ = load_fixed_nanochat_tokenizer(ROOT / "baselines/validation")
        ids = cls.tokenizer.encode(" la la la il il di", add_special_tokens=False).ids
        cls.masks = token_categories(cls.tokenizer, np.asarray(ids, dtype=np.uint16))

    def token(self, text):
        ids = self.tokenizer.encode(text, add_special_tokens=False).ids
        self.assertEqual(len(ids), 1, text)
        return ids[0]

    def marked_words(self, text, category):
        """Words rebuilt from the bytes of the tokens marked in `category`."""
        ids = np.asarray(self.tokenizer.encode(text, add_special_tokens=False).ids)
        pieces = token_bytes(self.tokenizer)
        mask = word_categories(ids, pieces)[category]
        return b"".join(pieces[i] for i, m in zip(ids, mask) if m).decode("utf-8").split()

    def test_split_function_words_count_as_whole_words(self):
        self.assertEqual(self.marked_words("Il gatto della vicina, una casa nella valle", "in_function_word"),
                         ["Il", "della", "una", "nella"])

    def test_accented_words_are_marked_whole(self):
        self.assertEqual(self.marked_words("Perchè la città è così bella, più di prima", "in_accented_word"),
                         ["Perchè", "città", "è", "così", "più"])

    def test_byte_fragments(self):
        # "più" -> "pi" + two single-byte halves of "ù" (also "così", "perciò")
        for word in ("più", "così", "perciò"):
            ids = self.tokenizer.encode(word, add_special_tokens=False).ids
            self.assertEqual(sum(bool(self.masks["byte_fragment"][i]) for i in ids), 2, word)
        self.assertFalse(self.masks["byte_fragment"][self.token(" la")])

    def test_frequency_bands_partition_the_vocabulary(self):
        bands = sum(self.masks[n].astype(int) for n in ("top_100", "top_1k", "top_10k", "rare"))
        self.assertTrue((bands == 1).all())
        self.assertTrue(self.masks["top_100"][self.token(" la")])


class WeightChangeTests(unittest.TestCase):
    def test_groups_cover_every_parameter_of_the_course_model(self):
        groups = {group_of(name) for name, _ in MiniPLE(MiniPLEConfig()).named_parameters()}
        self.assertNotIn("other", groups)

    def test_only_tables_change(self):
        with tempfile.TemporaryDirectory() as directory:
            model = tiny_model(0)
            before, after = Path(directory) / "a.pt", Path(directory) / "b.pt"
            torch.save({"model": model.state_dict(), "model_config": asdict(model.cfg)}, before)
            with torch.no_grad():
                model.token_embedding.weight.add_(0.01)
            torch.save({"model": model.state_dict(), "model_config": asdict(model.cfg)}, after)
            out = Path(directory) / "report.json"
            subprocess.run([sys.executable, str(ROOT / "scripts/analyze_weight_change.py"), str(before), str(after),
                            "--out", str(out)], check=True, capture_output=True)
            summary = json.loads(out.read_text())["summary"]
        self.assertGreater(summary["group:tables"]["relative_change"], 0)
        for key, row in summary.items():
            if key not in ("group:tables", "all"):
                self.assertEqual(row["relative_change"], 0.0, key)

    def test_layer_matrices_exclude_norm_weights(self):
        with tempfile.TemporaryDirectory() as directory:
            model = tiny_model(0)
            with torch.no_grad():
                for name, parameter in model.named_parameters():
                    if name.startswith("blocks.0.") and parameter.dim() == 1:
                        parameter.mul_(100.0)  # large, unchanged vector weights, as in the later layers of the 50B
            before, after = Path(directory) / "a.pt", Path(directory) / "b.pt"
            torch.save({"model": model.state_dict(), "model_config": asdict(model.cfg)}, before)
            matrices = {n: p for n, p in model.named_parameters() if n.startswith("blocks.0.") and p.dim() >= 2}
            with torch.no_grad():
                for parameter in matrices.values():
                    parameter.add_(0.01)
            torch.save({"model": model.state_dict(), "model_config": asdict(model.cfg)}, after)
            out = Path(directory) / "report.json"
            subprocess.run([sys.executable, str(ROOT / "scripts/analyze_weight_change.py"), str(before), str(after),
                            "--out", str(out)], check=True, capture_output=True)
            summary = json.loads(out.read_text())["summary"]
            original = torch.load(before, weights_only=False)["model"]
        delta = sum(0.01 ** 2 * p.numel() for p in matrices.values())
        norm = sum(float(original[n].double().square().sum()) for n in matrices)
        self.assertAlmostEqual(summary["layer_matrices:00"]["relative_change"], (delta / norm) ** 0.5, places=6)
        self.assertEqual(summary["layer_matrices:00"]["parameters"], sum(p.numel() for p in matrices.values()))
        self.assertLess(summary["layer:00"]["relative_change"], 0.5 * summary["layer_matrices:00"]["relative_change"])
        self.assertEqual(summary["layer_matrices:01"]["relative_change"], 0.0)


if __name__ == "__main__":
    unittest.main()
