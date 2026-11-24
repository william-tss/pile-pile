# Tokenizer statistics: Italian vs English (Phase 2C)

Measured on 2026-11-24 with the frozen course tokenizer (`baselines/validation/tokenizer.json`,
32,768 tokens, byte-level BPE) and `scripts/corpus_stats.py`.

- Italian: the 5,000-document FineWeb2 sample (`notes/data_sample.md`), 6.2M tokens.
- English: all of `baselines/validation/val_l2.bin` decoded back to text, 5.0M tokens.

```bash
.venv/bin/python scripts/corpus_stats.py --jsonl data/ita_sample/docs.jsonl --label FineWeb2-ita-sample
.venv/bin/python scripts/corpus_stats.py --token-bin baselines/validation/val_l2.bin --label val_l2
```

| Measure | Italian (FineWeb2 sample) | English (val_l2) | Italian / English |
|---|---:|---:|---:|
| Documents | 5,000 | 5,809 | |
| Tokens | 6,195,775 | 4,994,192 | |
| Bytes per token | 2.757 | 4.668 | 0.59 |
| Characters per token | 2.723 | 4.646 | 0.59 |
| Tokens per word (whitespace) | 2.366 | 1.342 | 1.76 |
| Document length, mean (tokens) | 1,239 | 860 | |
| Document length, median (tokens) | 721 | 451 | |
| Document length, 10th–90th percentile | 214–2,646 | 142–1,605 | |
| Documents longer than 2,048 tokens | 15.5% | 6.9% | |
| Accented letters per 1,000 characters | 5.21 | 0.04 | |
| Accented letters split across two tokens | 56.7% | 7.5% | |
| Non-ASCII characters split across tokens | 34.4% | 13.6% | |

Check against the handout: its English references (mean 861 / median 452 tokens, 4.72 bytes per
token) are close to these values (860 / 451, 4.67). The small differences come from decoding
the stream back to text (the last document is cut by the file end); the frozen `val_l2.bin` is
unchanged.

## What it means

- **Italian costs about 1.7× more tokens** than English for the same amount of text (4.67 / 2.76
  bytes per token). So 1B Italian tokens hold about as much text as 0.59B English tokens, and a
  2,048-token window holds about 5,600 Italian characters instead of about 9,500.
- More than half of the accented letters (à, è, é, ì, ò, ù…) are cut between two tokens: the
  tokenizer rarely learned Italian word pieces that contain them.
- Italian documents in this sample are longer than the English validation documents.

## Decision (roadmap Phase 2 decision point)

The rule was: if Italian costs more than about 1.8× the tokens of English, tokenizer extension
becomes a strong candidate for an extra experiment. Measured: 1.69× per byte, 1.76× per word,
so just below the threshold. With the two-week calendar the extras are out of scope anyway:
**the base plan keeps the original tokenizer**, and the report states this cost as a limitation.
Losses across languages are compared in bits per byte, not per token.

## Consequence for data preparation

The sample downloaded about 1.1 MB of compressed parquet per million Italian tokens. The full
Italian data (about 1.1–1.2B tokens) is therefore about 1.3 GB to download, around 20–30 minutes
at the speed measured today (about 1.2 MB/s), plus tokenization time on the CPU.
