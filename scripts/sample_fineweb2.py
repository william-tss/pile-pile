"""Download a small, reproducible random sample of FineWeb2 or FineWeb2-HQ Italian (ita_Latn).

Roadmap Phase 2B: the sample is for reading documents by hand and measuring
tokenizer/length statistics. It is NOT training data.

How the sample is drawn (all choices depend only on --seed and the pinned revision):
  1. pick --files train parquet files at random among all ita_Latn train files;
  2. in each file, pick --groups row groups at random (each holds ~1,000 documents);
  3. in each row group, keep --docs documents at random.
Only the selected row groups are fetched (HTTP range reads), so the download is small.

Output (in --out, which is git-ignored under data/):
  docs.jsonl     one JSON document per line (text plus source metadata)
  metadata.json  source, revision, license, exact files/row groups, counts, sha256

Examples:
  .venv/bin/python scripts/sample_fineweb2.py --out data/ita_sample
  .venv/bin/python scripts/sample_fineweb2.py --dataset fineweb2-hq --out data/ita_sample_hq
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import sys
import time

import pyarrow.parquet as pq
from huggingface_hub import HfApi, HfFileSystem

SUBSET = "ita_Latn"
COLUMNS = ["id", "url", "dump", "date", "language_score", "minhash_cluster_size", "text"]
# Pinned dataset revisions (commits on the Hugging Face Hub), checked on 2026-11-24.
DATASETS = {
    "fineweb2": {"repo": "HuggingFaceFW/fineweb-2",
                 "revision": "af9c13333eb981300149d5ca60a8e9d659b276b9",
                 "prefix": f"data/{SUBSET}/train/", "extra_columns": [],
                 "note": "FineWeb2 train split"},
    # Top 10% of FineWeb2 per language by a quality classifier; the large `embeddings`
    # column is never read.
    "fineweb2-hq": {"repo": "epfml/FineWeb2-HQ",
                    "revision": "c0c06e94fd3a44ae9e802b2b0fc533817601eb5e",
                    "prefix": f"{SUBSET}/", "extra_columns": ["quality_score"],
                    "note": "FineWeb2-HQ (single split)"},
}


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=Path("data/ita_sample"))
    parser.add_argument("--dataset", choices=sorted(DATASETS), default="fineweb2")
    parser.add_argument("--revision", help="Override the pinned revision of --dataset")
    parser.add_argument("--files", type=int, default=25, help="Train parquet files to sample from")
    parser.add_argument("--groups", type=int, default=2, help="Row groups per file")
    parser.add_argument("--docs", type=int, default=100, help="Documents kept per row group")
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()
    if min(args.files, args.groups, args.docs) < 1:
        parser.error("--files, --groups and --docs must be positive")
    if args.out.exists() and any(args.out.iterdir()):
        parser.error(f"{args.out} is not empty; choose another --out or remove it")

    spec = DATASETS[args.dataset]
    repo, revision = spec["repo"], args.revision or spec["revision"]
    columns = COLUMNS + spec["extra_columns"]
    rng = random.Random(args.seed)
    api, fs = HfApi(), HfFileSystem()
    files = sorted(f for f in api.list_repo_files(repo, repo_type="dataset", revision=revision)
                   if f.startswith(spec["prefix"]) and f.endswith(".parquet"))
    if args.files > len(files):
        parser.error(f"Only {len(files)} files are available")
    chosen_files = sorted(rng.sample(files, args.files))

    args.out.mkdir(parents=True, exist_ok=True)
    docs_path = args.out / "docs.jsonl"
    selections, written = [], 0
    start = time.perf_counter()
    with docs_path.open("w", encoding="utf-8") as out:
        for path in chosen_files:
            with fs.open(f"datasets/{repo}@{revision}/{path}", "rb") as handle:
                parquet = pq.ParquetFile(handle)
                n_groups = parquet.metadata.num_row_groups  # the last file of a dump can be small
                groups = sorted(rng.sample(range(n_groups), min(args.groups, n_groups)))
                for group in groups:
                    rows = parquet.read_row_group(group, columns=columns).to_pylist()
                    keep = sorted(rng.sample(range(len(rows)), min(args.docs, len(rows))))
                    for index in keep:
                        row = rows[index]
                        row.update(source_file=path, row_group=group, row_index=index)
                        out.write(json.dumps(row, ensure_ascii=False) + "\n")
                    written += len(keep)
                    selections.append({"file": path, "row_group": group, "rows_in_group": len(rows),
                                       "kept_rows": keep})
            print(f"{path}: row groups {groups} ({written} docs so far)", file=sys.stderr, flush=True)

    metadata = {
        "dataset": args.dataset, "source": f"https://huggingface.co/datasets/{repo}",
        "subset": SUBSET, "split": spec["note"],
        "revision": revision, "license": "ODC-By 1.0 (see the dataset card)",
        "purpose": "Inspection sample for roadmap Phase 2B; not used for training.",
        "seed": args.seed, "files_requested": args.files, "groups_per_file": args.groups,
        "docs_per_group": args.docs, "files_available": len(files),
        "documents": written, "selections": selections,
        "docs_sha256": hashlib.sha256(docs_path.read_bytes()).hexdigest(),
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seconds": round(time.perf_counter() - start, 1),
    }
    (args.out / "metadata.json").write_text(json.dumps(metadata, indent=1) + "\n", encoding="utf-8")
    print(f"Wrote {written} documents to {docs_path} in {metadata['seconds']}s", file=sys.stderr)


if __name__ == "__main__":
    main()
