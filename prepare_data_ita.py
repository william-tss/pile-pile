"""Prepare the frozen Italian corpus for track F: dev, test and train token files.

Source: FineWeb2 `ita_Latn` (HuggingFaceFW/fineweb-2, pinned revision), with no extra quality
filtering beyond the FineWeb2 pipeline (team decision, see notes/data_preparation.md).

- dev and test come from the FineWeb2 Italian `test` split, which FineWeb2 keeps out of
  training: its documents are shuffled with --seed and whole documents fill dev, then test;
- train comes from the FineWeb2 Italian `train` split: all row groups (about 1,000 documents
  each) are put in one fixed shuffled order, read in windows of --window-groups row groups,
  and the documents of each window are shuffled with a seed derived from --seed. Because the
  order is fixed before reading, a longer --train-tokens build starts with exactly the same
  bytes as a shorter one ("prefix-stable");
- every train document whose id, URL or exact text also appears anywhere in the FineWeb2
  Italian test split is dropped, so train is document-disjoint from dev and test;
- every document that contains text of the Italian evaluation benchmarks is dropped
  (decontamination.py);
- documents are tokenized with the frozen course tokenizer, prefixed with <|bos|> and stored
  as uint16; documents are never split across files.

Output (--out-dir, must not exist): train.bin, dev.bin, test.bin, {split}_docs.jsonl, dropped_docs.jsonl
(id, url and token count of every kept document), metadata.json (sources, settings, counts,
drops, sha256).

Examples:
  .venv/bin/python prepare_data_ita.py --out-dir data/ita_v1
  .venv/bin/python prepare_data_ita.py --out-dir /tmp/ita_tiny --train-tokens 300000 \
      --dev-tokens 50000 --test-tokens 50000
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import random
import sys
import time

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import HfApi, HfFileSystem

from decontamination import build_index
from tokenizer_utils import BOS_TOKEN, load_fixed_nanochat_tokenizer

ROOT = Path(__file__).resolve().parent
REPO = "HuggingFaceFW/fineweb-2"
REVISION = "af9c13333eb981300149d5ca60a8e9d659b276b9"  # pinned on 2026-11-24
SUBSET = "ita_Latn"
COLUMNS = ["id", "url", "text"]
FORMAT = "miniple-ita-v1"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--train-tokens", type=int, default=1_200_000_000)
    p.add_argument("--dev-tokens", type=int, default=2_500_000)
    p.add_argument("--test-tokens", type=int, default=5_000_000)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--window-groups", type=int, default=8,
                   help="Row groups read and shuffled together (about 1,000 documents each)")
    p.add_argument("--encode-batch-size", type=int, default=512)
    p.add_argument("--workers", type=int, default=8, help="Parallel row-group downloads")
    args = p.parse_args()
    for name in ("train_tokens", "dev_tokens", "test_tokens", "window_groups", "encode_batch_size", "workers"):
        if getattr(args, name) <= 0:
            p.error(f"--{name.replace('_', '-')} must be positive")
    return args


def text_key(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


class SplitWriter:
    """Appends whole tokenized documents to one uint16 file until its token target is reached."""

    def __init__(self, out_dir: Path, name: str, target: int, tokenizer):
        self.name, self.target, self.tokenizer = name, target, tokenizer
        self.bos = tokenizer.token_to_id(BOS_TOKEN)
        self.bin = (out_dir / f"{name}.bin").open("xb")
        self.docs = (out_dir / f"{name}_docs.jsonl").open("x", encoding="utf-8")
        self.tokens = 0
        self.documents = 0

    @property
    def full(self) -> bool:
        return self.tokens >= self.target

    def write_batch(self, docs: list[dict], encode_batch_size: int) -> int:
        """Write documents in order until full; return how many were consumed."""
        used = 0
        for start in range(0, len(docs), encode_batch_size):
            batch = docs[start:start + encode_batch_size]
            encodings = self.tokenizer.encode_batch([d["text"] for d in batch], add_special_tokens=False)
            for doc, enc in zip(batch, encodings):
                if self.full:
                    return used
                ids = np.asarray([self.bos] + enc.ids, dtype=np.uint16)
                ids.tofile(self.bin)
                self.docs.write(json.dumps({"id": doc["id"], "url": doc["url"], "tokens": len(ids),
                                            **({"source": doc["source"]} if "source" in doc else {})}) + "\n")
                self.tokens += len(ids)
                self.documents += 1
                used += 1
        return used

    def close(self):
        self.bin.close()
        self.docs.close()


def read_group(fs: HfFileSystem, path: str, group: int) -> list[dict]:
    with fs.open(f"datasets/{REPO}@{REVISION}/{path}", "rb") as handle:
        rows = pq.ParquetFile(handle).read_row_group(group, columns=COLUMNS).to_pylist()
    for index, row in enumerate(rows):
        row["source"] = f"{path.rsplit('/', 1)[-1]}:{group}:{index}"
    return rows


def train_group_order(api: HfApi, fs: HfFileSystem, seed: int, workers: int) -> list[tuple[str, int]]:
    files = sorted(f for f in api.list_repo_files(REPO, repo_type="dataset", revision=REVISION)
                   if f.startswith(f"data/{SUBSET}/train/") and f.endswith(".parquet"))

    def count(path):
        with fs.open(f"datasets/{REPO}@{REVISION}/{path}", "rb") as handle:
            return pq.ParquetFile(handle).metadata.num_row_groups

    with ThreadPoolExecutor(workers) as pool:
        counts = list(pool.map(count, files))
    groups = [(path, g) for path, n in zip(files, counts) for g in range(n)]
    random.Random(seed + 1).shuffle(groups)
    return groups


def main():
    args = parse_args()
    if args.out_dir.exists():
        raise FileExistsError(f"{args.out_dir} exists; frozen corpora are never overwritten, use a new directory")
    tokenizer, tokenizer_path = load_fixed_nanochat_tokenizer(ROOT / "baselines/validation")
    print("Building benchmark index ...", flush=True)
    index = build_index()
    api, fs = HfApi(), HfFileSystem()
    args.out_dir.mkdir(parents=True)
    start_time = time.perf_counter()
    drops = {split: Counter() for split in ("dev", "test", "train")}
    drop_log = (args.out_dir / "dropped_docs.jsonl").open("x", encoding="utf-8")

    def log_drop(split: str, doc: dict, reason: str, **extra):
        drop_log.write(json.dumps({"split": split, "id": doc["id"], "url": doc["url"], "reason": reason,
                                   **({"source": doc["source"]} if "source" in doc else {}), **extra},
                                  ensure_ascii=False) + "\n")

    def contaminated(split: str, doc: dict) -> bool:
        hits = index.find(doc["text"])
        for task in {task for task, _ in hits}:
            drops[split][f"benchmark:{task}"] += 1
        if hits:
            drops[split]["benchmark_documents"] += 1
            log_drop(split, doc, "benchmark", items=sorted(f"{task}:{item}" for task, item in hits))
        return bool(hits)

    # 1. dev and test from the FineWeb2 test split.
    test_files = sorted(f for f in api.list_repo_files(REPO, repo_type="dataset", revision=REVISION)
                        if f.startswith(f"data/{SUBSET}/test/") and f.endswith(".parquet"))
    heldout = []
    for path in test_files:
        with fs.open(f"datasets/{REPO}@{REVISION}/{path}", "rb") as handle:
            heldout += pq.ParquetFile(handle).read(columns=COLUMNS).to_pylist()
    heldout_ids = {d["id"] for d in heldout}
    heldout_urls = {d["url"] for d in heldout}
    heldout_texts = {text_key(d["text"]) for d in heldout}
    order = list(range(len(heldout)))
    random.Random(args.seed).shuffle(order)
    writers = {name: SplitWriter(args.out_dir, name, getattr(args, f"{name}_tokens"), tokenizer)
               for name in ("dev", "test", "train")}
    cursor = 0
    for name in ("dev", "test"):
        writer = writers[name]
        while not writer.full:
            if cursor >= len(order):
                raise RuntimeError(f"FineWeb2 test split exhausted while filling {name}")
            doc = heldout[order[cursor]]
            cursor += 1
            if not contaminated(name, doc):
                writer.write_batch([doc], 1)
        print(f"{name}: {writer.tokens:,} tokens, {writer.documents:,} documents", flush=True)

    # 2. train from the FineWeb2 train split, in a fixed shuffled row-group order.
    print("Listing train row groups ...", flush=True)
    groups = train_group_order(api, fs, args.seed, args.workers)
    order_digest = hashlib.sha256(json.dumps(groups).encode()).hexdigest()
    train = writers["train"]
    windows = 0
    with ThreadPoolExecutor(args.workers) as pool:
        for window_start in range(0, len(groups), args.window_groups):
            if train.full:
                break
            window = groups[window_start:window_start + args.window_groups]
            docs = [d for rows in pool.map(lambda g: read_group(fs, *g), window) for d in rows]
            random.Random(args.seed * 1_000_003 + windows).shuffle(docs)
            windows += 1
            # Check and write in chunks, so drop counts only cover documents examined before the stop.
            for chunk_start in range(0, len(docs), args.encode_batch_size):
                if train.full:
                    break
                kept = []
                for doc in docs[chunk_start:chunk_start + args.encode_batch_size]:
                    matches = [key for key, found in (("id", doc["id"] in heldout_ids),
                                                      ("url", doc["url"] in heldout_urls),
                                                      ("text", text_key(doc["text"]) in heldout_texts)) if found]
                    if matches:
                        drops["train"]["also_in_fineweb2_test_split"] += 1
                        log_drop("train", doc, "also_in_fineweb2_test_split", matched_by=matches)
                    elif not contaminated("train", doc):
                        kept.append(doc)
                train.write_batch(kept, args.encode_batch_size)
            elapsed = time.perf_counter() - start_time
            print(f"train: {train.tokens:,}/{args.train_tokens:,} tokens, {train.documents:,} documents, "
                  f"{windows} windows, {elapsed / 60:.1f} min", flush=True)
    if not train.full:
        raise RuntimeError("FineWeb2 train split exhausted before --train-tokens")

    for writer in writers.values():
        writer.close()
    drop_log.close()
    files = {}
    for name, writer in writers.items():
        files[name] = {"file": f"{name}.bin", "tokens": writer.tokens, "documents": writer.documents,
                       "target_tokens": writer.target,
                       "sha256": sha256_file(args.out_dir / f"{name}.bin"),
                       "docs_manifest": f"{name}_docs.jsonl",
                       "docs_manifest_sha256": sha256_file(args.out_dir / f"{name}_docs.jsonl"),
                       "dropped": dict(drops[name])}
    metadata = {
        "format": FORMAT,
        "vocab_size": tokenizer.get_vocab_size(),
        "dtype": "uint16",
        "bos_token_id": tokenizer.token_to_id(BOS_TOKEN),
        "document_delimiter": BOS_TOKEN,
        "documents_split_across_files": False,
        "tokenizer": {"path": str(tokenizer_path.relative_to(ROOT)), "sha256": sha256_file(tokenizer_path)},
        "source": {"dataset": REPO, "subset": SUBSET, "revision": REVISION,
                   "license": "ODC-By 1.0 (FineWeb2 dataset card)",
                   "dev_test_split": "FineWeb2 test", "train_split": "FineWeb2 train",
                   "extra_quality_filters": "none (FineWeb2 pipeline only)"},
        "splits": files,
        "dropped_docs": {"file": "dropped_docs.jsonl", "sha256": sha256_file(args.out_dir / "dropped_docs.jsonl")},
        "train_order": {"row_groups_total": len(groups), "row_groups_read": windows * args.window_groups,
                        "window_groups": args.window_groups, "order_sha256": order_digest,
                        "prefix_stable": True},
        "decontamination": {"module": "decontamination.py", "rule": "13-gram overlap; whole phrase for 8-12 words; "
                            "shorter benchmark texts not searched", "index_stats": dict(index.stats)},
        "seed": args.seed,
        "packages": {name: version(name) for name in ("datasets", "huggingface_hub", "numpy", "pyarrow", "tokenizers")},
        "python": sys.version.split()[0],
        "command": " ".join(sys.argv),
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "minutes": round((time.perf_counter() - start_time) / 60, 1),
    }
    (args.out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "dropped"} | {"dropped": v["dropped"]}
                      for k, v in files.items()}, indent=2))


if __name__ == "__main__":
    main()
