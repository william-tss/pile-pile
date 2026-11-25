# Data preparation (Phase 3)

Frozen corpora for all Italian adaptation runs. Once prepared, these files are never
overwritten: a different corpus goes into a new directory with a ledger row explaining why.
Every run records the SHA256 values below.

## Decisions (2026-11-25)

- **Source:** FineWeb2 `ita_Latn` (`HuggingFaceFW/fineweb-2`, revision
  `af9c13333eb981300149d5ca60a8e9d659b276b9`, ODC-By 1.0), see `notes/data_source_compare.md`.
- **No extra quality filters** beyond the FineWeb2 pipeline (URL blocklist, GlotLID language
  identification, global per-language MinHash deduplication, FineWeb quality filters, email/IP
  anonymization, per the dataset card). Our 50-document reading found 20–30% low-quality
  documents (`notes/data_sample.md`); this is reported as a limitation.
- **dev and test** come from the FineWeb2 Italian `test` split (41,029 documents, about 50M
  tokens), which FineWeb2 keeps out of training. **train** comes from the `train` split.
- **Sizes:** dev about 2.5M tokens (decisions: learning-rate choice, monitoring); test about 5M
  tokens (final numbers only, Phase 8); train about 1.2B tokens (R1 uses 1B; R2 uses the same
  documents in the same order, 0.9B; pilots use the beginning); English replay about 250M tokens.
- **Decontamination** against the four Italian evaluation tasks (`decontamination.py`).
- **Prefix-stable train:** a longer build (for example 4B tokens for a later longer run) starts
  with exactly the same bytes, so it can be produced later, or regenerated on the GPU machine,
  and checked by SHA256.

## Italian corpus: `data/ita_v2` (current)

Command:

```bash
.venv/bin/python prepare_data_ita.py --out-dir data/ita_v2
```

How it works (`prepare_data_ita.py`):

- dev/test: the documents of the FineWeb2 test split are shuffled with seed 1234; whole
  documents fill dev, then test;
- train: all train row groups (about 1,000 documents each) are put in one order shuffled with
  seed 1235 and read in windows of 8; documents inside a window are shuffled with a seed derived
  from the window index; the build stops after the document that reaches the target;
- a train document is dropped if its id, URL or exact text appears anywhere in the FineWeb2
  test split (all 41,029 documents, not only those used for dev/test);
- a document in any split is dropped if it contains benchmark text (rule below);
- tokens: frozen course tokenizer (sha256 `78025606…`), `<|bos|>` before every document, uint16,
  documents never split across files; `{split}_docs.jsonl` lists the id, URL, token count (and
  for train the source file, row group and row) of every kept document; `dropped_docs.jsonl` lists
  every dropped document with the reason (and the matched benchmark items or keys).

Results: see the table below (filled after the build).

## Decontamination rule

`decontamination.py`, items from `ita_benchmarks.py` (the exact splits and revisions used by
`scripts/evaluate_ita.py`): HellaSwag-ita validation (10,042), ARC-Easy-ita test (2,376),
XCOPA-it test (500), ItaCoLA test (975).

- Benchmark texts are taken as the model sees them: for HellaSwag-ita the same cleaning as the
  evaluation (`evals/ita_eval/ita_utils.py`) removes WikiHow markers such as `[intestazione]`.
- Normalization: Unicode NFKC, lower case, every non-alphanumeric character becomes a space.
- Texts with ≥ 13 words: contaminated if a document contains any 13 consecutive words.
- Texts with 8–12 words: contaminated if the whole text appears.
- Texts with < 8 words are not searched (too generic): 188 ARC texts, 1,304 XCOPA texts (mostly
  single answer options), 735 of the 975 ItaCoLA sentences. This is a limitation: short ItaCoLA
  sentences could appear in training text without being detected.
- Index: 1,410,569 distinct 13-grams and 3,046 phrases.
- Checks: 0 hits on the 5,000-document FineWeb2 sample and the 4,900-document FineWeb2-HQ
  sample; positive control: 158 of 158 real benchmark texts planted in a document were found (and 100 of
  100 HellaSwag-ita texts after the marker fix).

## English replay: `data/eng_replay_v1`

Command (course script, unchanged):

```bash
.venv/bin/python prepare_data.py --out-dir data/eng_replay_v1 \
  --stage1-tokens 260000000 --mix-start-tokens 250000000 --decay-tokens 4000000 \
  --val-tokens 5000000 --validation-reference baselines/validation/val_l2.bin \
  --tokenizer-json baselines/validation/tokenizer.json
```

`prepare_data.py` first rebuilds the English validation stream and stops if it differs from the
frozen `baselines/validation/val_l2.bin`; the replay file is `stage1_l2.bin` (the next 250M
tokens of the same Ultra-FineWeb L2 stream, document-disjoint from validation). The small
`decay_*` files are by-products of the course script and are not used.

The 50B model was trained with seed 1337 on a single traversal of the same pinned Ultra-FineWeb
stream (`baselines/50b/launch_plan.json`), but with an earlier version of `prepare_data.py`
(sha256 `ffeb58a6…` in `baselines/50b/source_manifest.json`; ours is `6eae72e0…`). The replay
text is therefore very likely, but not verified, to be text the 50B has already seen.

Results: see the table below (filled after the build).

## Results (2026-11-25, Mac)

### `data/ita_v2` (current; built in 14.7 min; about 2.5 GB on disk)

| Split | Tokens | Documents | sha256 (`.bin`) | sha256 (`_docs.jsonl`) |
|---|---:|---:|---|---|
| dev | 2,501,360 | 1,982 | `9c3023c72fda4f62d54ef58d018b52fa205f479fec58d33bda5c82f398ab99ba` | `56c75715d175a4f3b329723de9cf1a255107b2ee3871a669d7d0bb5548b42270` |
| test | 5,000,193 | 4,234 | `5f3b80c0897c2ae99db3b371546fcf15b9d95500264f9195702fdadd1e8ebd5c` | `3c7e0b3894da88d9090d20581f273731b098993779bcec71694d2c05b95547ab` |
| train | 1,200,001,115 | 997,119 | `2487254a5288b97b743802d3317569a0991917549d9cf9a32fd0acf527f39bad` | `cf9ef4f7a056b76560ab39fbb7a780db5de9b4f52e99cba3f28a25dea4711e8e` |

`dropped_docs.jsonl` sha256 `e4a9284cffb08522e843bca38ef22702d5aabd9539fcdc4630b4f197e8e9c8b4`.

- Train read 1,000 of 238,995 row groups (order sha256 `585934f8…`).
- Dropped from train: 68 documents whose URL also appears in the FineWeb2 test split (the same
  page crawled at another time; no id or exact-text match), and 6 documents containing
  HellaSwag-ita text: wikihow.it ("Controllare l'eccesso di sudore"), two pages copying a WikiHow
  guide on Facebook, two on eating disorders, one on a home-made room spray. Dropped from
  dev/test: none.
- Checks on the files: no duplicate ids inside a split; no id shared between splits; token
  count of every file equals the metadata; every file starts with `<|bos|>`; all ids < 32,768.

### `data/ita_v1` (superseded, never used for training)

Same command and settings before the HellaSwag marker fix: dev and test identical to v2; train
1,200,000,863 tokens, 997,115 documents (sha256 `abf4072c…`), dropping 5 HellaSwag-ita documents
instead of 6 (it missed the wikihow.it page). Built twice (`data/ita_v1` and `data/ita_v1_rerun`):
all files identical byte for byte, which shows that the build is reproducible at full scale.
Some Hugging Face downloads returned HTTP 504 and were retried by the client without effect on
the output.

### `data/eng_replay_v1` (built in 3.5 min; about 0.5 GB on disk)

| File | Tokens | sha256 | Use |
|---|---:|---|---|
| `val_l2.bin` | 5,000,001 | `cd9b0e5cbf20e45922905d249a1dfe397d66abe886aa622d2632eaeb604e81a8` | identical to the frozen `baselines/validation/val_l2.bin` (checked by the script and by `cmp`) |
| `stage1_l2.bin` | 250,000,001 | `a769239a82d677320949c27d2c960695a38735b41dd9af643d7760d0ae4269c7` | English replay |
| `decay_l2.bin`, `decay_l3_*.bin` | 10.5M, 3.25M, 3.25M | — | by-products, not used |
