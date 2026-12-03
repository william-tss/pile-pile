"""Checks for train_adapt.py on a tiny model and tiny synthetic corpora (CPU, a few seconds)."""
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
import train_adapt  # noqa: E402
from model import MiniPLE  # noqa: E402
from test_init_weights import TINY, tiny_model  # noqa: E402


class MixerTests(unittest.TestCase):
    def test_english_share_is_exact_on_every_prefix(self):
        for replay in (0.0, 0.1, 0.25, 0.3):
            mixer = train_adapt.LanguageMixer(replay)
            english = 0
            for n in range(1, 1001):
                english += mixer.next() == "eng"
                self.assertEqual(english, math.floor(n * mixer.share), (replay, n))

    def test_resume_continues_the_same_sequence(self):
        straight = train_adapt.LanguageMixer(0.1)
        expected = [straight.next() for _ in range(80)]
        first = train_adapt.LanguageMixer(0.1)
        got = [first.next() for _ in range(37)]
        second = train_adapt.LanguageMixer(0.1)
        second.load_state_dict(first.state_dict())
        got += [second.next() for _ in range(43)]
        self.assertEqual(got, expected)
        with self.assertRaises(ValueError):
            train_adapt.LanguageMixer(0.25).load_state_dict(first.state_dict())


def write_tokens(path: Path, n: int, seed: int) -> str:
    np.random.default_rng(seed).integers(0, 32_768, n, dtype=np.uint16).tofile(path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


class TinyRunTests(unittest.TestCase):
    """Runs train_adapt.main in-process on synthetic data with a tiny model on CPU."""

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        root = Path(self.directory.name)
        self.ita, self.eng = root / "ita", root / "eng"
        self.ita.mkdir()
        self.eng.mkdir()
        splits = {}
        for name, n, seed in (("train", 6_000, 1), ("dev", 2_000, 2)):
            sha = write_tokens(self.ita / f"{name}.bin", n, seed)
            splits[name] = {"file": f"{name}.bin", "tokens": n, "sha256": sha}
        (self.ita / "metadata.json").write_text(json.dumps(
            {"format": "miniple-ita-v1", "vocab_size": 32_768, "dtype": "uint16", "splits": splits}))
        write_tokens(self.eng / "stage1_l2.bin", 3_000, 3)
        (self.eng / "metadata.json").write_text(json.dumps(
            {"vocab_size": 32_768, "files": {"stage1_l2.bin": 3_000}}))
        self.val = root / "val.bin"
        write_tokens(self.val, 2_000, 4)
        self.init = root / "init.pt"
        source = tiny_model(0)
        torch.save({"model": source.state_dict(), "model_config": asdict(source.cfg), "step": 9,
                    "schedule": {"tokens_per_step": 100}}, self.init)
        self.root = root
        # The tiny validation file stands in for the frozen course validation.
        patcher = patch.object(train_adapt, "verify_validation_reference", lambda path: "ok")
        patcher.start()
        self.addCleanup(patcher.stop)

    def argv(self, out: str, *extra: str):
        return ["--ita-dir", str(self.ita), "--replay-dir", str(self.eng), "--replay", "0.25",
                "--val-file", str(self.val), "--out-dir", str(self.root / out),
                "--total-tokens", str(8 * 2 * 32 * 2), "--micro-batch", "2", "--grad-accum", "2",
                "--seq-len", "32", "--warmup-tokens", "128", "--decay-fraction", "0.25",
                "--eval-interval", "4", "--eval-sequences", "4", "--eval-seq-len", "32", "--save-interval", "0",
                "--log-interval", "1", "--device", "cpu", "--dtype", "fp32",
                "--attn", "sdpa", "--loss-backend", "chunked", *extra]

    def events(self, out: str):
        return [json.loads(line) for line in (self.root / out / "metrics.jsonl").read_text().splitlines()]

    def test_resume_gives_identical_weights_and_accounting(self):
        train_adapt.main(self.argv("straight", "--init-weights", str(self.init)))
        train_adapt.main(self.argv("split", "--init-weights", str(self.init), "--stop-after-steps", "3"))
        self.assertTrue((self.root / "split/latest.pt").exists())
        self.assertFalse((self.root / "split/final.pt").exists())
        train_adapt.main(self.argv("split", "--resume", str(self.root / "split/latest.pt")))
        a = torch.load(self.root / "straight/final.pt", weights_only=False)
        b = torch.load(self.root / "split/final.pt", weights_only=False)
        for name, tensor in a["model"].items():
            self.assertTrue(torch.equal(tensor, b["model"][name]), name)
        for out in ("straight", "split"):
            done = self.events(out)[-1]
            self.assertEqual(done["event"], "complete")
            # 8 steps x 2 micro-batches = 16; 25% English -> 4 x (2 x 32) tokens
            self.assertEqual(done["eng_tokens"], 4 * 64)
            self.assertEqual(done["ita_tokens"], 12 * 64)
            self.assertEqual((self.root / out / "status").read_text().strip(), "complete")
        self.assertEqual(b["schedule"]["init_weights"]["sha256"], a["schedule"]["init_weights"]["sha256"])

    def test_step_zero_validation_is_the_initial_model(self):
        train_adapt.main(self.argv("zero", "--init-weights", str(self.init), "--stop-after-steps", "1"))
        first = [e for e in self.events("zero") if e["event"] == "validation"][0]
        self.assertEqual(first["step"], 0)
        model = tiny_model(0)
        loader = train_adapt.MemmapTokenLoader(self.ita / "dev.bin", 2, 32, torch.device("cpu"), 0)
        expected = train_adapt.evaluate(model, loader, 4, torch.device("cpu"), torch.float32)
        self.assertAlmostEqual(first["dev_ita_loss"], expected, places=6)

    def test_learning_rate_schedule(self):
        train_adapt.main(self.argv("lr", "--init-weights", str(self.init)))
        factors = [e["lr_factor"] for e in self.events("lr") if e["event"] == "train"]
        # warmup 1 step, stable until step 6, decay over the last 2 steps to zero
        self.assertEqual(factors, [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0])

    def test_refuses_existing_run_and_mismatched_resume(self):
        train_adapt.main(self.argv("guard", "--init-weights", str(self.init), "--stop-after-steps", "2"))
        with self.assertRaises(SystemExit):
            train_adapt.main(self.argv("guard", "--init-weights", str(self.init)))
        with self.assertRaisesRegex(ValueError, "lr"):
            train_adapt.main(self.argv("guard", "--resume", str(self.root / "guard/latest.pt"), "--lr", "1e-4"))

    def test_refuses_schedules_that_would_repeat_data(self):
        with self.assertRaisesRegex(ValueError, "never repeated"):
            train_adapt.main(self.argv("big", "--init-weights", str(self.init), "--total-tokens", "100000"))

    def test_stopped_run_checks_only_the_data_it_reads(self):
        # English only, 50-step schedule: the full plan needs 50 x 2 x 64 = 6,400 English tokens but
        # the source has 3,000. Stopped after 3 steps it reads 384 (the re-warm check case).
        args = ("--init-weights", str(self.init), "--replay", "1", "--stop-ita-evals", "0",
                "--total-tokens", str(50 * 2 * 32 * 2))
        with self.assertRaisesRegex(ValueError, "never repeated"):
            train_adapt.main(self.argv("rewarm_full", *args))
        train_adapt.main(self.argv("rewarm", *args, "--stop-after-steps", "3"))
        state = torch.load(self.root / "rewarm/latest.pt", weights_only=False)
        self.assertEqual(state["step"], 2)  # index of the last completed step: 3 steps done
        self.assertEqual(state["schedule"]["total_steps"], 50)
        self.assertEqual(state["loader_states"]["eng"]["pos"], 3 * 2 * 64)
        # Resuming without the stop needs the whole plan again, so it is refused.
        with self.assertRaisesRegex(ValueError, "never repeated"):
            train_adapt.main(self.argv("rewarm", "--resume", str(self.root / "rewarm/latest.pt"), "--replay", "1",
                                       "--stop-ita-evals", "0", "--total-tokens", str(50 * 2 * 32 * 2)))

    def test_refuses_changed_corpus(self):
        with (self.ita / "train.bin").open("r+b") as f:
            f.write(b"\x00\x01")
        with self.assertRaisesRegex(ValueError, "sha256"):
            train_adapt.main(self.argv("changed", "--init-weights", str(self.init)))

    def test_tables_only_trains_only_the_token_tables(self):
        train_adapt.main(self.argv("tables", "--init-weights", str(self.init), "--train-only", "tables"))
        initial = torch.load(self.init, weights_only=False)["model"]
        final = torch.load(self.root / "tables/final.pt", weights_only=False)
        changed = {name for name, tensor in final["model"].items() if not torch.equal(tensor, initial[name])}
        self.assertEqual(changed, set(train_adapt.TABLE_PARAMETERS))
        expected = sum(initial[name].numel() for name in train_adapt.TABLE_PARAMETERS)
        self.assertEqual(final["schedule"]["trainable_parameters"], expected)
        self.assertEqual(final["schedule"]["trainable"], "tables")

    def test_tables_only_resume_gives_identical_weights(self):
        train_adapt.main(self.argv("t_straight", "--init-weights", str(self.init), "--train-only", "tables"))
        train_adapt.main(self.argv("t_split", "--init-weights", str(self.init), "--train-only", "tables",
                                   "--stop-after-steps", "3"))
        with self.assertRaisesRegex(ValueError, "trainable"):
            train_adapt.main(self.argv("t_split", "--resume", str(self.root / "t_split/latest.pt")))
        train_adapt.main(self.argv("t_split", "--resume", str(self.root / "t_split/latest.pt"),
                                   "--train-only", "tables"))
        a = torch.load(self.root / "t_straight/final.pt", weights_only=False)["model"]
        b = torch.load(self.root / "t_split/final.pt", weights_only=False)["model"]
        for name, tensor in a.items():
            self.assertTrue(torch.equal(tensor, b[name]), name)


    # --- proposal version 3: start offset, English only, clipped steps, automatic stops, snapshots

    def test_italian_start_token_reads_a_later_slice(self):
        train_adapt.main(self.argv("offset", "--init-weights", str(self.init), "--replay", "0",
                                   "--ita-start-token", "4000", "--stop-after-steps", "3"))
        state = torch.load(self.root / "offset/latest.pt", weights_only=False)
        self.assertEqual(state["schedule"]["ita_start_token"], 4000)
        # 3 steps x 2 micro-batches x 2 x 32 tokens read after token 4,000
        self.assertEqual(state["loader_states"]["ita"]["pos"], 4000 + 3 * 2 * 64)
        with self.assertRaisesRegex(ValueError, "ita_start_token"):
            train_adapt.main(self.argv("offset", "--resume", str(self.root / "offset/latest.pt"), "--replay", "0"))
        with self.assertRaisesRegex(ValueError, "never repeated"):
            train_adapt.main(self.argv("late", "--init-weights", str(self.init), "--ita-start-token", "5500"))

    def test_english_only_replay(self):
        train_adapt.main(self.argv("english", "--init-weights", str(self.init), "--replay", "1",
                                   "--stop-ita-evals", "0"))
        done = self.events("english")[-1]
        self.assertEqual((done["event"], done["ita_tokens"], done["eng_tokens"]), ("complete", 0, 16 * 64))

    def test_clipped_steps_are_counted_and_survive_resume(self):
        train_adapt.main(self.argv("noclip", "--init-weights", str(self.init), "--grad-clip", "1e6"))
        self.assertEqual(self.events("noclip")[-1]["clipped_steps"], 0)
        train_adapt.main(self.argv("clip", "--init-weights", str(self.init), "--grad-clip", "1e-6"))
        events = self.events("clip")
        self.assertEqual(events[-1]["clipped_steps"], 8)
        train = [e for e in events if e["event"] == "train"]
        self.assertEqual([e["clipped_steps_window"] for e in train], [1] * 8)
        self.assertEqual(train[-1]["clipped_steps_total"], 8)
        train_adapt.main(self.argv("clip_split", "--init-weights", str(self.init), "--grad-clip", "1e-6",
                                   "--stop-after-steps", "3"))
        train_adapt.main(self.argv("clip_split", "--resume", str(self.root / "clip_split/latest.pt"),
                                   "--grad-clip", "1e-6"))
        self.assertEqual(self.events("clip_split")[-1]["clipped_steps"], 8)

    def test_non_finite_validation_stops_the_run(self):
        real = train_adapt.evaluate
        calls = []

        def evaluate(*a, **k):
            calls.append(1)
            return float("nan") if len(calls) > 2 else real(*a, **k)  # finite at step 0, NaN at step 4

        with patch.object(train_adapt, "evaluate", evaluate), self.assertRaises(SystemExit) as stopped:
            train_adapt.main(self.argv("nan", "--init-weights", str(self.init)))
        self.assertEqual(stopped.exception.code, 3)
        last = self.events("nan")[-1]
        self.assertEqual((last["event"], last["step"], last["automatic"]), ("stopped", 4, True))
        self.assertIn("non-finite", last["reason"])
        self.assertTrue((self.root / "nan/status").read_text().startswith("stopped at step 4"))
        self.assertFalse((self.root / "nan/final.pt").exists())

    def test_non_finite_gradient_stops_the_run(self):
        error = RuntimeError("The total norm of order 2.0 for gradients from `parameters` is non-finite, "
                             "so it cannot be clipped.")
        with patch("torch.nn.utils.clip_grad_norm_", side_effect=error), self.assertRaises(SystemExit) as stopped:
            train_adapt.main(self.argv("nan_grad", "--init-weights", str(self.init)))
        self.assertEqual(stopped.exception.code, 3)
        last = self.events("nan_grad")[-1]
        self.assertEqual((last["event"], last["step"]), ("stopped", 0))
        self.assertIn("non-finite gradient", last["reason"])

    def test_snapshots_are_model_only_checkpoints(self):
        train_adapt.main(self.argv("snap", "--init-weights", str(self.init), "--snapshot-fractions", "0.25,0.5"))
        snapshots = [e for e in self.events("snap") if e["event"] == "snapshot"]
        self.assertEqual([e["step"] for e in snapshots], [2, 4])
        state = torch.load(self.root / "snap/snapshot_step00004.pt", weights_only=False)
        self.assertNotIn("optimizer", state)
        model = MiniPLE(train_adapt.MiniPLEConfig.from_checkpoint(state["model_config"]))
        model.load_state_dict(state["model"], strict=True)
        self.assertEqual(hashlib.sha256((self.root / "snap/snapshot_step00004.pt").read_bytes()).hexdigest(),
                         snapshots[1]["checkpoint_sha256"])


class StopRuleTests(unittest.TestCase):
    """stop_reason(monitor, step, dev, val, warmup_steps, stop_ita_evals, stop_eng_nats)"""

    def run_rules(self, evaluations, warmup=62, ita=2, eng=3.0):
        monitor = train_adapt.new_monitor()
        return [train_adapt.stop_reason(monitor, step, dev, val, warmup, ita, eng) for step, dev, val in evaluations]

    def test_step_zero_only_records_references(self):
        self.assertEqual(self.run_rules([(0, 4.2, 2.8)]), [None])

    def test_italian_rule_needs_two_consecutive_post_warmup_evaluations(self):
        reasons = self.run_rules([(0, 4.2, 2.8), (50, 5.0, 2.9), (250, 4.3, 3.0), (500, 4.1, 3.1),
                                  (750, 4.3, 3.2), (1000, 4.4, 3.2)])
        self.assertEqual(reasons[:5], [None] * 5)  # step 50 is inside warmup; 500 resets the count
        self.assertIn("Italian dev loss", reasons[5])
        self.assertEqual(self.run_rules([(0, 4.2, 2.8), (250, 4.3, 3.0), (500, 4.4, 3.0)], ita=0), [None] * 3)

    def test_large_english_forgetting_alone_never_stops(self):
        reasons = self.run_rules([(0, 4.2, 2.8), (250, 3.5, 6.5), (500, 3.2, 7.5), (750, 3.0, 9.0)])
        self.assertEqual(reasons, [None] * 4)

    def test_english_divergence_while_italian_stalls_stops(self):
        reasons = self.run_rules([(0, 4.2, 2.8), (250, 3.5, 4.0), (500, 3.6, 6.0)])
        self.assertEqual(reasons[:2], [None, None])
        self.assertIn("English validation loss", reasons[2])
        self.assertEqual(self.run_rules([(0, 4.2, 2.8), (250, 3.5, 4.0), (500, 3.6, 6.0)], eng=0), [None] * 3)

    def test_non_finite_losses_stop(self):
        self.assertIn("non-finite", self.run_rules([(0, 4.2, 2.8), (250, float("nan"), 3.0)])[1])
        self.assertIn("non-finite", self.run_rules([(0, 4.2, float("inf"))])[0])

    def test_mixer_accepts_english_only(self):
        mixer = train_adapt.LanguageMixer(1.0)
        self.assertEqual({mixer.next() for _ in range(10)}, {"eng"})
        with self.assertRaises(ValueError):
            train_adapt.LanguageMixer(1.5)


class TableSizeTests(unittest.TestCase):
    def test_course_model_tables(self):
        from model import MiniPLEConfig

        named = dict(MiniPLE(MiniPLEConfig()).named_parameters())
        self.assertEqual(sum(named[name].numel() for name in train_adapt.TABLE_PARAMETERS), 58_720_256)
        self.assertEqual(sum(p.numel() for p in named.values()), 146_496_016)


ITA_DIR = ROOT / "data/ita_v2"
REPLAY_DIR = ROOT / "data/eng_replay_v1"


@unittest.skipUnless(__import__("os").environ.get("RUN_50B_INIT_CHECK") == "1"
                     and (ROOT / "baselines/50b/final_l3_mix.pt").exists()
                     and (ITA_DIR / "metadata.json").exists() and (REPLAY_DIR / "metadata.json").exists(),
                     "set RUN_50B_INIT_CHECK=1 (needs the 50B checkpoint, data/ita_v2 and data/eng_replay_v1)")
class Real50BAdaptTest(unittest.TestCase):
    """Step-0 evaluation of a real adaptation run equals the course protocol on the 50B (~5 min, CPU)."""

    def test_step_zero_losses_and_one_step(self):
        from test_init_weights import REFERENCE_LOSS_CPU_FP32

        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "run"
            train_adapt.main([
                "--init-weights", str(ROOT / "baselines/50b/final_l3_mix.pt"),
                "--ita-dir", str(ITA_DIR), "--replay-dir", str(REPLAY_DIR), "--replay", "0.1",
                "--out-dir", str(out), "--total-tokens", str(256 * 20), "--micro-batch", "1",
                "--grad-accum", "1", "--seq-len", "256", "--warmup-tokens", "256",
                "--eval-sequences", "128", "--eval-batch", "4", "--eval-seq-len", "2048",
                "--eval-interval", "0", "--save-interval", "0", "--stop-after-steps", "1",
                "--device", "cpu", "--dtype", "fp32", "--attn", "sdpa", "--loss-backend", "chunked"])
            events = [json.loads(line) for line in (out / "metrics.jsonl").read_text().splitlines()]
        zero = [e for e in events if e["event"] == "validation"][0]
        print(f"\n50B step 0: dev Italian loss {zero['dev_ita_loss']:.6f}, val English loss {zero['val_eng_loss']:.6f}")
        self.assertTrue(math.isclose(zero["val_eng_loss"], REFERENCE_LOSS_CPU_FP32, rel_tol=0, abs_tol=1e-6))
        train = [e for e in events if e["event"] == "train"]
        self.assertEqual(len(train), 1)
        self.assertTrue(math.isfinite(train[0]["loss"]))
        self.assertEqual(events[-1]["event"], "stopped")
        start = events[0]["schedule"]
        self.assertEqual(start["init_weights"]["sha256"],
                         "957249a427b31e4237063cdc70d789551da6971c3da106a27a8c623d043a7898")


if __name__ == "__main__":
    unittest.main()
