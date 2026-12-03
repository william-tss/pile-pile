"""Checks for scripts/frequency_control.py (control B) on a tiny model and synthetic tokens (CPU)."""
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))
import evaluate_loss_ita  # noqa: E402
import frequency_control as fc  # noqa: E402
from test_init_weights import tiny_model  # noqa: E402
from train import MemmapTokenLoader  # noqa: E402

SEQ = 32


def write(path: Path, tokens: np.ndarray) -> dict:
    tokens.astype(np.uint16).tofile(path)
    return {"file": path.name, "tokens": int(len(tokens)), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


class GradientTests(unittest.TestCase):
    def test_closed_form_matches_autograd(self):
        torch.manual_seed(0)
        hidden, weight = torch.randn(37, 16), torch.randn(50, 16)
        bias = torch.randn(50, requires_grad=True)
        targets = torch.randint(0, 50, (37,))
        expected = F.cross_entropy(hidden @ weight.T + bias, targets, reduction="sum")
        expected.backward()
        total, grad = fc.biased_ce_and_grad(hidden, weight, bias.detach(), targets, chunk=8, want_grad=True)
        self.assertAlmostEqual(total, float(expected.detach()), places=3)
        torch.testing.assert_close(grad, bias.grad, rtol=1e-5, atol=1e-5)


class ControlBTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.ita = self.root / "ita"
        self.ita.mkdir()
        rng = np.random.default_rng(0)
        # First 2,048 train tokens: 90% from ids 100..109 (a skewed "Italian" frequency profile);
        # the rest uniform, so a fit that read past --train-tokens would learn something else.
        head = np.where(rng.random(2_048) < 0.9, rng.integers(100, 110, 2_048), rng.integers(0, 32_768, 2_048))
        tail = rng.integers(0, 32_768, 4_000)
        splits = {"train": write(self.ita / "train.bin", np.concatenate([head, tail])),
                  "dev": write(self.ita / "dev.bin", rng.integers(0, 32_768, 1_000)),
                  "test": write(self.ita / "test.bin", rng.integers(0, 32_768, 1_000))}
        (self.ita / "metadata.json").write_text(json.dumps(
            {"format": "miniple-ita-v1", "source": {"dataset": "synthetic", "revision": "test"},
             "vocab_size": 32_768, "dtype": "uint16", "splits": splits}))
        self.model = tiny_model(0)
        self.checkpoint = self.root / "r0.pt"
        torch.save({"model": self.model.state_dict(), "model_config": asdict(self.model.cfg), "step": 9},
                   self.checkpoint)

    def fit(self, out: str, *extra: str):
        fc.main(["fit", "--checkpoint", str(self.checkpoint), "--ita-dir", str(self.ita), "--seq-len", str(SEQ),
                 "--train-tokens", "2048", "--batch-size", "4", "--lr", "0.1", "--device", "cpu",
                 "--log-interval", "100", "--out-dir", str(self.root / out), *extra])
        return json.loads((self.root / out / "fit.json").read_text())

    def score(self, bias: Path, out: str, split: str = "dev"):
        fc.main(["score", "--bias", str(bias), "--checkpoint", str(self.checkpoint), "--ita-dir", str(self.ita),
                 "--split", split, "--seq-len", str(SEQ), "--device", "cpu", "--dtype", "fp32",
                 "--out", str(self.root / out)])
        return json.loads((self.root / out).read_text())

    def test_zero_bias_scores_equal_r0(self):
        zero = self.root / "zero.pt"
        torch.save({"format": fc.FORMAT, "bias": torch.zeros(32_768),
                    "base_checkpoint": {"sha256": fc.sha256_file(self.checkpoint)}}, zero)
        report = self.score(zero, "zero_dev.json")
        loader = MemmapTokenLoader(self.ita / "dev.bin", 4, SEQ, torch.device("cpu"), seed=0)
        model, _ = fc.load_model(self.checkpoint, torch.device("cpu"))
        expected = evaluate_loss_ita.window_losses(model, loader, report["sequences"], torch.device("cpu"),
                                                   torch.float32)
        self.assertEqual(report["sequences"], (1_000 - 1) // SEQ)
        np.testing.assert_allclose(report["window_losses"], expected, rtol=0, atol=1e-5)
        self.assertAlmostEqual(report["loss"], float(np.mean(report["window_losses"])), places=12)

    def test_fit_learns_the_frequency_profile_from_the_first_tokens_only(self):
        report = self.fit("b")
        self.assertEqual(report["train_source"]["tokens"], 2_048)
        self.assertEqual(report["steps"], 2_048 // SEQ // 4)
        self.assertLess(report["last_step_ce"], report["first_step_ce"] - 1.0)
        bias = torch.load(self.root / "b/bias.pt", weights_only=True)["bias"]
        self.assertEqual(set(torch.topk(bias, 10).indices.tolist()), set(range(100, 110)))
        # A fitted bias file is accepted by `score` (dev here is uniform noise, so no gain expected).
        held_out = self.score(self.root / "b/bias.pt", "b_dev.json")
        self.assertTrue(np.isfinite(held_out["loss"]))
        self.assertEqual(held_out["bias_sha256"], report["bias"]["sha256_file"])

    def test_model_weights_stay_fixed(self):
        before = {k: v.clone() for k, v in torch.load(self.checkpoint, weights_only=False)["model"].items()}
        self.fit("b_fixed")
        after = torch.load(self.checkpoint, weights_only=False)["model"]
        for name, tensor in before.items():
            self.assertTrue(torch.equal(tensor, after[name]), name)
        model, _ = fc.load_model(self.checkpoint, torch.device("cpu"))
        self.assertFalse(any(p.requires_grad for p in model.parameters()))

    def test_l2_keeps_unseen_tokens_bounded(self):
        weak = self.fit("weak", "--l2", "0")
        strong = self.fit("strong", "--l2", "10")
        self.assertLess(strong["bias"]["norm"], weak["bias"]["norm"])

    def test_refuses_bias_from_another_checkpoint_and_too_much_data(self):
        other = self.root / "other.pt"
        torch.save({"format": fc.FORMAT, "bias": torch.zeros(32_768), "base_checkpoint": {"sha256": "0" * 64}}, other)
        with self.assertRaisesRegex(ValueError, "different base checkpoint"):
            self.score(other, "other.json")
        with self.assertRaisesRegex(ValueError, "train-tokens"):
            self.fit("too_much", "--train-tokens", "10000000")

    def test_refuses_changed_train_split(self):
        with (self.ita / "train.bin").open("r+b") as f:
            f.write(b"\x01\x02")
        with self.assertRaisesRegex(ValueError, "sha256"):
            self.fit("changed")


if __name__ == "__main__":
    unittest.main()
