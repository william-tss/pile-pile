"""End-to-end checks of prepare_data_ita.py on tiny builds (needs network, about 2 minutes):

  RUN_NETWORK_TESTS=1 .venv/bin/python -m unittest tests.test_prepare_data_ita -v

Checks: a rerun gives identical files; a longer --train-tokens build keeps dev/test identical
and starts with the shorter train file byte for byte (prefix-stable); splits share no
document; one <|bos|> per document; tokens decode back to the FineWeb2 source text.
"""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


@unittest.skipUnless(os.environ.get("RUN_NETWORK_TESTS") == "1", "set RUN_NETWORK_TESTS=1 (downloads ~70 MB)")
class PrepareDataItaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        root = Path(cls.directory.name)
        cls.dirs = {}
        for name, train_tokens in (("a", 300_000), ("b", 300_000), ("c", 900_000)):
            cls.dirs[name] = root / name
            subprocess.run([sys.executable, str(ROOT / "prepare_data_ita.py"), "--out-dir", str(cls.dirs[name]),
                            "--train-tokens", str(train_tokens), "--dev-tokens", "50000",
                            "--test-tokens", "50000"], check=True, cwd=ROOT, capture_output=True)
        cls.meta = {k: json.loads((d / "metadata.json").read_text()) for k, d in cls.dirs.items()}

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def test_rerun_is_identical(self):
        for split in ("dev", "test", "train"):
            for key in ("sha256", "docs_manifest_sha256"):
                self.assertEqual(self.meta["a"]["splits"][split][key], self.meta["b"]["splits"][split][key])

    def test_longer_build_is_prefix_stable(self):
        for split in ("dev", "test"):
            self.assertEqual(self.meta["a"]["splits"][split]["sha256"], self.meta["c"]["splits"][split]["sha256"])
        short = (self.dirs["a"] / "train.bin").read_bytes()
        long = (self.dirs["c"] / "train.bin").read_bytes()
        self.assertGreater(len(long), len(short))
        self.assertTrue(long.startswith(short))

    def test_splits_are_document_disjoint(self):
        ids = {s: [json.loads(line)["id"] for line in (self.dirs["c"] / f"{s}_docs.jsonl").read_text().splitlines()]
               for s in ("dev", "test", "train")}
        for s in ids:
            self.assertEqual(len(ids[s]), len(set(ids[s])), s)
        self.assertFalse(set(ids["dev"]) & set(ids["test"]))
        self.assertFalse(set(ids["train"]) & (set(ids["dev"]) | set(ids["test"])))

    def test_documents_round_trip(self):
        import pyarrow.parquet as pq
        from huggingface_hub import HfFileSystem
        from prepare_data_ita import REPO, REVISION
        from tokenizer_utils import load_fixed_nanochat_tokenizer

        tokenizer, _ = load_fixed_nanochat_tokenizer(ROOT / "baselines/validation")
        bos = tokenizer.token_to_id("<|bos|>")
        tokens = np.fromfile(self.dirs["c"] / "train.bin", dtype=np.uint16)
        docs = [json.loads(line) for line in (self.dirs["c"] / "train_docs.jsonl").read_text().splitlines()]
        starts = np.flatnonzero(tokens == bos)
        self.assertEqual(len(starts), len(docs))
        self.assertEqual(sum(d["tokens"] for d in docs), len(tokens))
        fs = HfFileSystem()
        for i in (0, len(docs) - 1):
            name, group, row = docs[i]["source"].split(":")
            with fs.open(f"datasets/{REPO}@{REVISION}/data/ita_Latn/train/{name}", "rb") as handle:
                source = pq.ParquetFile(handle).read_row_group(int(group), columns=["text"]).column("text")[int(row)].as_py()
            end = starts[i + 1] if i + 1 < len(starts) else len(tokens)
            self.assertEqual(tokenizer.decode(tokens[starts[i] + 1:end].tolist(), skip_special_tokens=False), source)


if __name__ == "__main__":
    unittest.main()
