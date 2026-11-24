"""Tokenizer and document-length statistics for a text sample (roadmap Phase 2C).

Inputs:
  --jsonl FILE     one JSON document per line with a "text" field (e.g. data/ita_sample/docs.jsonl)
  --token-bin FILE a uint16 token stream with <|bos|> before each document (e.g. baselines/validation/val_l2.bin);
                   documents are decoded back to text so both inputs are measured the same way

Reports tokens per word / character / byte, document lengths in tokens, and how often
accented letters are split across token boundaries (the tokenizer is byte-level BPE, so an
accented letter such as "è" is two UTF-8 bytes and may end up spread over two tokens).

Example:
  .venv/bin/python scripts/corpus_stats.py --jsonl data/ita_sample/docs.jsonl --label FineWeb2-ita-sample
  .venv/bin/python scripts/corpus_stats.py --token-bin baselines/validation/val_l2.bin --label val_l2
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tokenizer_utils import load_fixed_nanochat_tokenizer  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ACCENTED = set("àèéìíîòóùúÀÈÉÌÍÎÒÓÙÚ")


def byte_decoder() -> dict[str, int]:
    """Inverse of the GPT-2 byte-to-unicode table used by byte-level BPE vocabularies."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def load_texts(args, tokenizer) -> list[str]:
    if args.jsonl:
        with args.jsonl.open(encoding="utf-8") as f:
            return [json.loads(line)["text"] for line in f if line.strip()]
    tokens = np.fromfile(args.token_bin, dtype=np.uint16)
    bos = tokenizer.token_to_id("<|bos|>")
    starts = np.flatnonzero(tokens == bos)
    docs = []
    for begin, end in zip(starts, list(starts[1:]) + [len(tokens)]):
        ids = tokens[begin + 1:end].tolist()
        if ids:
            docs.append(tokenizer.decode(ids, skip_special_tokens=False))
    return docs


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--jsonl", type=Path)
    source.add_argument("--token-bin", type=Path)
    parser.add_argument("--label", required=True)
    parser.add_argument("--out", type=Path, help="Optional JSON output path")
    args = parser.parse_args()

    tokenizer, _ = load_fixed_nanochat_tokenizer(ROOT / "baselines/validation")
    decode_byte = byte_decoder()
    texts = load_texts(args, tokenizer)
    encodings = tokenizer.encode_batch(texts, add_special_tokens=False)

    lengths, chars, n_bytes, words = [], 0, 0, 0
    accented, accented_split, nonascii, nonascii_split, mismatched = 0, 0, 0, 0, 0
    for text, enc in zip(texts, encodings):
        lengths.append(len(enc.ids))
        raw = text.encode("utf-8")
        chars += len(text)
        n_bytes += len(raw)
        words += len(text.split())
        pieces = [bytes(decode_byte[c] for c in tokenizer.id_to_token(i)) for i in enc.ids]
        if b"".join(pieces) != raw:  # should not happen for a byte-level vocabulary
            mismatched += 1
            continue
        boundaries, position = set(), 0
        for piece in pieces:
            position += len(piece)
            boundaries.add(position)
        position = 0
        for char in text:
            size = len(char.encode("utf-8"))
            if size > 1:
                split = any(b in boundaries for b in range(position + 1, position + size))
                nonascii += 1
                nonascii_split += split
                if char in ACCENTED:
                    accented += 1
                    accented_split += split
            position += size

    tokens = sum(lengths)
    report = {
        "label": args.label, "source": str(args.jsonl or args.token_bin),
        "documents": len(texts), "tokens": tokens, "characters": chars, "utf8_bytes": n_bytes,
        "words": words,
        "tokens_per_word": round(tokens / words, 3), "chars_per_token": round(chars / tokens, 3),
        "bytes_per_token": round(n_bytes / tokens, 3),
        "doc_tokens_mean": round(statistics.fmean(lengths), 1),
        "doc_tokens_median": statistics.median(lengths),
        "doc_tokens_p10": int(np.percentile(lengths, 10)), "doc_tokens_p90": int(np.percentile(lengths, 90)),
        "share_docs_under_100_tokens": round(sum(n < 100 for n in lengths) / len(lengths), 4),
        "share_docs_over_2048_tokens": round(sum(n > 2048 for n in lengths) / len(lengths), 4),
        "accented_letters": accented,
        "accented_letters_per_1000_chars": round(1000 * accented / chars, 2),
        "share_accented_split_across_tokens": round(accented_split / accented, 4) if accented else None,
        "non_ascii_chars": nonascii,
        "share_non_ascii_split_across_tokens": round(nonascii_split / nonascii, 4) if nonascii else None,
        "documents_skipped_byte_mismatch": mismatched,
    }
    text = json.dumps(report, indent=2)
    print(text)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n")


if __name__ == "__main__":
    main()
