"""Check that the prepared corpora are byte-identical to the frozen ones (notes/frozen_data.json).

Used after regenerating the data on another machine (for example the GPU instance), so every
run trains and evaluates on exactly the same bytes as on the Mac. Standard library only.

Example:
  python3 scripts/verify_data.py            # all files in the manifest
  python3 scripts/verify_data.py --only data/ita_v2
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", type=Path, default=ROOT / "notes/frozen_data.json")
    parser.add_argument("--only", help="Check only paths starting with this prefix")
    args = parser.parse_args()
    files = json.loads(args.manifest.read_text())["files"]
    failures = checked = 0
    for name, expected in files.items():
        if args.only and not name.startswith(args.only):
            continue
        checked += 1
        path = ROOT / name
        if not path.exists():
            print(f"MISSING  {name}")
            failures += 1
            continue
        if path.stat().st_size != expected["bytes"]:
            print(f"SIZE     {name}: {path.stat().st_size:,} bytes, expected {expected['bytes']:,}")
            failures += 1
            continue
        actual = sha256_file(path)
        if actual != expected["sha256"]:
            print(f"SHA256   {name}: {actual}, expected {expected['sha256']}")
            failures += 1
        else:
            print(f"OK       {name}")
    if not checked:
        print("FAIL: no manifest file matched the selection")
        return 1
    print(f"PASS: all {checked} checked files are identical to the frozen corpora" if not failures
          else f"FAIL: {failures} file(s) differ; do not train on this data")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
