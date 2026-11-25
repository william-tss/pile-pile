"""Checks for train.py --init-weights (continued pretraining from pretrained weights only).

Fast tests use a tiny model. The real-checkpoint test is opt-in because it evaluates the 50B
model on the frozen validation stream (about 2 minutes on a Mac CPU):

  RUN_50B_INIT_CHECK=1 .venv/bin/python -m unittest tests.test_init_weights -v
"""
from dataclasses import asdict, replace
import hashlib
import math
import os
from pathlib import Path
import sys
import tempfile
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from model import MiniPLE, MiniPLEConfig  # noqa: E402
import train  # noqa: E402

TINY = MiniPLEConfig(vocab_size=32_768, max_seq_len=64, n_layers=2, d_model=64, d_ff=128,
                     n_heads=2, n_kv_heads=1, head_dim=32, local_window=8,
                     attention_pattern="GL", ple_dim=8, attn_backend="sdpa", loss_backend="chunked")
CHECKPOINT_50B = ROOT / "baselines/50b/final_l3_mix.pt"
# Course protocol loss of the 50B (128 x 2048 tokens of val_l2.bin), measured on 2026-11-25 with
# scripts/evaluate_loss.py --device cpu --dtype fp32 (torch 2.8.0, macOS arm64).
REFERENCE_LOSS_CPU_FP32 = 2.796269528567791
REFERENCE_LOSS_TRAINING_LOG = 2.7997181564569473  # last validation in baselines/50b/metrics.jsonl (GPU, bf16)


def tiny_model(seed: int, cfg: MiniPLEConfig = TINY) -> MiniPLE:
    torch.manual_seed(seed)
    return MiniPLE(replace(cfg))


class InitWeightsTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "source.pt"

    def save(self, source: MiniPLE, **overrides):
        payload = {"model": source.state_dict(), "model_config": asdict(source.cfg),
                   "step": 9, "schedule": {"tokens_per_step": 100},
                   "optimizer": {"must": "be ignored"}}
        payload.update(overrides)
        torch.save(payload, self.path)

    def test_copies_every_tensor_and_records_lineage(self):
        source = tiny_model(0)
        self.save(source)
        target = tiny_model(1)
        self.assertFalse(torch.equal(source.token_embedding.weight, target.token_embedding.weight))
        lineage = train.load_initial_weights(target, self.path)
        for name, tensor in source.state_dict().items():
            self.assertTrue(torch.equal(tensor, target.state_dict()[name]), name)
        self.assertEqual(lineage["sha256"], hashlib.sha256(self.path.read_bytes()).hexdigest())
        self.assertEqual(lineage["source_completed_steps"], 10)
        self.assertEqual(lineage["source_training_tokens"], 1000)

    def test_runtime_only_fields_may_differ(self):
        source = tiny_model(0, replace(TINY, attn_backend="auto", loss_backend="auto", ce_chunk_size=512))
        self.save(source)
        train.load_initial_weights(tiny_model(1), self.path)

    def test_architecture_mismatch_is_refused(self):
        self.save(tiny_model(0, replace(TINY, local_window=16)))
        with self.assertRaisesRegex(ValueError, "local_window"):
            train.load_initial_weights(tiny_model(1), self.path)

    def test_missing_or_extra_tensor_is_refused(self):
        weights = tiny_model(0).state_dict()
        weights.pop("token_embedding.weight")
        self.save(tiny_model(0), model=weights)
        with self.assertRaisesRegex(ValueError, "missing=\\['token_embedding.weight'\\]"):
            train.load_initial_weights(tiny_model(1), self.path)
        weights = tiny_model(0).state_dict()
        weights["extra.weight"] = torch.zeros(1)
        self.save(tiny_model(0), model=weights)
        with self.assertRaisesRegex(ValueError, "unexpected=\\['extra.weight'\\]"):
            train.load_initial_weights(tiny_model(1), self.path)

    def test_not_a_training_checkpoint_is_refused(self):
        torch.save({"weights": {}}, self.path)
        with self.assertRaisesRegex(ValueError, "no 'model' entry"):
            train.load_initial_weights(tiny_model(1), self.path)

    def test_parser_default_is_scratch_training(self):
        old_argv = sys.argv
        try:
            sys.argv = ["train.py", "--data-dir", "unused"]
            args = train.parse_args()
        finally:
            sys.argv = old_argv
        self.assertIsNone(args.init_weights)
        self.assertIsNone(args.resume)


@unittest.skipUnless(os.environ.get("RUN_50B_INIT_CHECK") == "1" and CHECKPOINT_50B.exists(),
                     "set RUN_50B_INIT_CHECK=1 (needs baselines/50b/final_l3_mix.pt)")
class Real50BInitTest(unittest.TestCase):
    def test_initial_loss_equals_the_50b_model(self):
        device = torch.device("cpu")
        cfg = MiniPLEConfig(vocab_size=32_768)  # what train.py builds for --init-weights
        cfg.attn_backend, cfg.loss_backend = "sdpa", "chunked"
        model = MiniPLE(cfg).to(device)
        self.assertEqual(model.num_parameters(), 146_496_016)
        lineage = train.load_initial_weights(model, CHECKPOINT_50B)
        self.assertEqual(lineage["sha256"],
                         "957249a427b31e4237063cdc70d789551da6971c3da106a27a8c623d043a7898")
        self.assertEqual(lineage["source_training_tokens"], 49_999_872_000)
        # Same loader settings as scripts/evaluate_loss.py (batch 4, seed 1387).
        loader = train.MemmapTokenLoader(ROOT / "baselines/validation/val_l2.bin", 4, 2048, device, seed=1387)
        loss = train.evaluate(model, loader, 128, device, torch.float32)
        print(f"\ninitial validation loss after --init-weights: {loss:.6f}")
        self.assertTrue(math.isclose(loss, REFERENCE_LOSS_CPU_FP32, rel_tol=0, abs_tol=1e-6), loss)
        self.assertTrue(math.isclose(loss, REFERENCE_LOSS_TRAINING_LOG, rel_tol=0, abs_tol=0.01), loss)


if __name__ == "__main__":
    unittest.main()
