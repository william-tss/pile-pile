# Data source comparison: FineWeb2 vs FineWeb2-HQ (Italian)

Question: should the Italian training data come from raw FineWeb2 `ita_Latn` (current roadmap
decision) or from FineWeb2-HQ `ita_Latn` (top 10% of FineWeb2 by a quality classifier)?
See `notes/data_sample.md` for why this came up.

## Samples

| | FineWeb2 | FineWeb2-HQ |
|---|---|---|
| Dataset | `HuggingFaceFW/fineweb-2` | `epfml/FineWeb2-HQ` |
| Revision | `af9c13333eb981300149d5ca60a8e9d659b276b9` | `c0c06e94fd3a44ae9e802b2b0fc533817601eb5e` |
| Sample | 5,000 docs, `data/ita_sample/` | 4,900 docs, `data/ita_sample_hq/` |

Both drawn with `scripts/sample_fineweb2.py` (seed 1234: 25 random files, 2 random row groups per
file, 100 random documents per row group; the last HQ file has a single row group, hence 4,900).

```bash
.venv/bin/python scripts/sample_fineweb2.py --out data/ita_sample
.venv/bin/python scripts/sample_fineweb2.py --dataset fineweb2-hq --out data/ita_sample_hq
```

## Automatic comparison (2026-11-24)

| Signal | FineWeb2 | FineWeb2-HQ |
|---|---:|---:|
| Documents with ≥ 10 lines and < 30% of lines ending in punctuation | 9.4% | 2.7% |
| Documents containing adult keywords (porno, escort, vibratore, xxx) | 3.6% | 0.4% |
| Documents with shop phrases (aggiungi al carrello, spedizione gratuita, IVA inclusa) | 0.9% | 0.0% |
| Documents mentioning "cookie" | 2.9% | 0.7% |
| Bytes per token (frozen tokenizer) | 2.757 | 2.743 |
| Document length, median / mean (tokens) | 721 / 1,239 | 501 / 1,077 |
| Most frequent domains | yahoo answers, tripadvisor, local news, matrimonio.com | euronews, movieplayer, swissinfo, sputniknews, wikipedia, topwar.ru |

Keyword counts are crude signals (a keyword can appear in a harmless text); they only show a
direction. Tokenizer cost is the same for both sources.

Points to keep in mind about HQ:

- The classifier favours "structured and knowledge-rich" text (dataset card), so the mix shifts
  towards news, encyclopedic and reference text, away from forums, reviews and personal blogs.
- Frequent domains include outlets such as `it.sputniknews.com` and `it.topwar.ru` (state-aligned
  or propaganda sources translated into Italian). If HQ is chosen, the report should mention it;
  a domain blocklist is an option.
- `it.wikipedia.org` is present: the contamination check against ItaEval (Phase 3) matters more.

## Blind reading (to do: team)

`data/blind_compare/read_20.md` holds 20 documents, 10 from each source (the 10 FineWeb2 ones
are not among the 50 already read), shuffled, with source and URL hidden. The key is in
`data/blind_compare/key.json`: open it only after every row below is filled.

Rules agreed before reading:

- Mark a problem only when it affects a substantial part of the document (a single menu line
  or a closing "contact us" line is not `boiler`).
- `quality`: **1** = not useful for training (spam, lists, broken text); **2** = usable but
  mediocre; **3** = good, well-written prose.
- If two people read, each fills a copy independently; discuss disagreements afterwards.

| Doc | boiler | spam | mt | adult | lang | short | quality (1–3) | note |
|---:|---|---|---|---|---|---|---:|---|
| 1 | | | | | |x             | 2 | |
| 2 |x |x | | |x | |1 | |
| 3 | | | | | | |3 | |
| 4 | | | | | |x |3 | |
| 5 | | | | | | |3 | |
| 6 | | | | | | |2 | |
| 7 | | | | | |x | 3 | |
| 8 | | | | | | |2 | |
| 9 | | | | | |x     | 3 | |
| 10 | | | | | | |2 | |
| 11 | | | | | | |3 | |
| 12 | | | | | | | 1 | |
| 13 | | | | | | | 3 | |
| 14 | | | | | | |3 | |
| 15 | | | | | | |2 | |
| 16 | | | | | | |3 | |
| 17 | | | | | | |1 | |
| 18 | | | | | |x |1 | |
| 19 | | | | | | |2 | |
| 20 | | | | | | |2 | |

## Results after unblinding (2026-11-24)

| | FineWeb2 | FineWeb2-HQ |
|---|---:|---:|
| Documents (blind doc numbers) | 2, 3, 4, 6, 10, 12, 13, 14, 15, 17 | 1, 5, 7, 8, 9, 11, 16, 18, 19, 20 |
| Quality scores | 1, 3, 3, 2, 2, 1, 3, 3, 2, 1 | 2, 3, 3, 2, 3, 3, 3, 1, 2, 2 |
| Mean quality | 2.10 | 2.40 |
| Quality 1 (not useful) | 3 | 1 |
| Quality 3 (good prose) | 4 | 5 |
| With at least one problem marked | 2 (one is `short` only) | 4 (all `short`) |

- The difference in mean quality (0.30) is **not statistically meaningful** with 10 documents
  per source: a permutation test gives two-sided p = 0.57. The blind reading alone does not
  decide the question.
- `short` was marked on 4 HQ documents: consistent with the shorter HQ documents in the
  automatic comparison (median 501 vs 721 tokens).
- The worst FineWeb2 document (#2, gotlinks.com) is keyword spam with a URL made of search
  words, the same pattern as #40 and #41 in the 50-document reading.
- The only HQ document scored 1 (#18, esercizi.zanichelli.it) is a school multiple-choice
  exercise (A/B/C/D options). Pages like this are close to the format of ItaEval questions: the
  contamination check in Phase 3 must look for them.
- Documents #12 and #17 (FineWeb2) were scored 1 with no problem marked: both are promotional
  texts (a tourism event, a training course). The rubric has no `promo` column; if promotional
  text counts as "not useful", that should be written into the rubric.

## Decision

- Evidence: the automatic signals on about 5,000 documents per source all point the same way
  (fewer keyword-spam, adult, shop and boilerplate pages in HQ); the blind reading of 20 documents
  leans the same way but is too small to confirm it on its own; HQ is selected by a quality
  classifier like the English Ultra-FineWeb data of the 50B model, which makes the Italian-vs-
  English comparison cleaner.
- **Chosen source: FineWeb2 `ita_Latn`** (team decision, 2026-11-24). The roadmap decision is
  unchanged; FineWeb2-HQ is not used.
- Consequences to carry forward:
  - Phase 3 needs our own filters for the problems found by hand (keyword/SEO spam, adult
    content, shop and listing pages); rule-based filters are blunt (see `notes/data_sample.md`),
    so each rule must be checked on the read documents before it is used.
  - The report must state the limitation: the English data of the 50B (Ultra-FineWeb) is
    classifier-selected, the Italian data is not, so part of any Italian-vs-English difference
    may come from data quality rather than language.
  - The contamination check against ItaEval also covers school multiple-choice pages.
