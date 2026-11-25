# Italian benchmarks (Phase 2A)

Benchmark chosen with the instructor: **ItaEval** (Attanasio et al., "ItaEval: A CALAMITA
Challenge", CLiC-it 2024, https://aclanthology.org/2024.clicit-1.117; reference implementation
[RiTA-nlp/ita-eval](https://github.com/RiTA-nlp/ita-eval), a fork of lm-evaluation-harness).
ItaEval has 18 tasks in three groups: natural language understanding (`itaeval_nlu`),
commonsense and factual knowledge (`itaeval_cfk`), bias, fairness and safety (`itaeval_bfs`).

## How we run it

`scripts/evaluate_ita.py`: same model adapter (`MiniPLEHarness` from `scripts/evaluate.py`,
unchanged), same zero-shot setting and seeds as the course's English evaluation, pinned
dataset revisions. Task definitions are copied into `evals/ita_eval/` (see its README for the
source commit and the changes); `xcopa_it` comes from the pinned harness.

```bash
uv pip install --python .venv/bin/python -r requirements-eval.txt   # lm_eval 0.4.14.dev0 (pinned commit)
.venv/bin/python scripts/evaluate_ita.py --limit 20 --out runs/eval_ita_50b_limit20.json   # smoke test
.venv/bin/python scripts/evaluate_ita.py --out runs/eval_ita_50b_full.json                 # full run
```

## Selected tasks

| Task | Data | Origin | Items (split) | Choices | Chance | Primary metric | English counterpart (50B score) |
|---|---|---|---|---:|---:|---|---|
| `hellaswag_ita_mp` | `RiTA-nlp/hellaswag_ita` @ `dfe58f1` | translation of HellaSwag; method not documented on the dataset card | see results (validation) | 4 | 25% | `acc_norm` | hellaswag `acc_norm` 0.392 |
| `arc_easy_ita_mp` | `RiTA-nlp/ai2_arc_ita` @ `e1987ba` | machine translation of ARC-Easy (TowerInstruct-7B-v0.2, per the dataset card) | see results (test) | 3–5 | ≈25% | `acc` | arc_easy `acc` 0.584 |
| `xcopa_it` | `cambridgeltl/xcopa` @ `042f789` | XCOPA: COPA translated into Italian by people | see results (test) | 2 | 50% | `acc` | (COPA not in the course set) |
| `itacola_mp` | `gsarti/itacola` parquet conversion @ `e4130d4` | ItaCoLA: native Italian acceptability judgements | see results (test) | 2 (Sì/No) | MCC 0 | `mcc` | — |

Why these: they are multiple-choice tasks scored by likelihood, which is what the course
adapter supports and what a 146M base model can show progress on. HellaSwag and ARC-Easy have
English twins in the course evaluation, so the same items can be compared in both languages
before and after adaptation. XCOPA and ItaCoLA are human-made Italian data (translated by
people, and native), as a check that translated-benchmark scores are not the whole story (the
track rules say translated benchmarks alone do not establish Italian ability).

Excluded, with reasons:

- `arc_challenge_ita`: the 50B is at chance on English ARC-Challenge (`acc` 0.260), so the
  Italian version cannot show a change.
- `mmmlu_ita`, `belebele_ita`: answers are letters (A–D) after a long prompt; models of this size
  score at chance on such formats even in English.
- `squad_it`, `news_sum_*`, `truthfulqa_gen_ita`: generative; the course adapter implements only
  likelihood scoring (`generate_until` raises `NotImplementedError`).
- `sentipolc`, `ironita_*`, `haspeede2_*` and the bias/safety group: few-shot classification of
  tweets or bias probes; outside the question of this project.

## Differences from the official ItaEval setup

- Zero-shot for every task (ItaEval uses few-shot for some, e.g. 5-shot ItaCoLA), to match the
  course's English protocol. Scores are therefore not comparable with the ItaEval leaderboard.
- ItaCoLA's custom macro-F1 is dropped; `acc` and MCC are kept.

## Smoke test (2026-11-25, `--limit 20`, CPU)

All four tasks load and run: 80 items in 41 s. With 20 items the standard error is about
±0.10, so these numbers only show that the pipeline works.

## Full results, original 50B (R0)

Run on 2026-11-25 on the Mac CPU, no `--limit`: 21 minutes for all four tasks
(`runs/eval_ita_50b_full.json`, git-ignored; command above). No truncated requests.

| Task | Items | Primary metric | 50B Italian | ± std. error | Chance | 50B on the English twin |
|---|---:|---|---:|---:|---:|---:|
| `hellaswag_ita_mp` | 10,042 | `acc_norm` | 0.293 | 0.005 | 0.25 | 0.392 |
| `arc_easy_ita_mp` | 2,376 | `acc` | 0.271 | 0.009 | ≈0.25 | 0.584 |
| `xcopa_it` | 500 | `acc` | 0.496 | 0.022 | 0.50 | — |
| `itacola_mp` | 975 | `mcc` | 0.000 | — | 0 | — |

Other metrics: `hellaswag_ita_mp` `acc` 0.270; `arc_easy_ita_mp` `acc_norm` 0.300; `itacola_mp`
`acc` 0.158.

What it means:

- The 50B is close to chance in Italian on every task. Only HellaSwag is clearly above chance
  (+4.3 points, about 9 standard errors). On the same ARC-Easy questions it drops from 58.4%
  in English to 27.1% in Italian.
- ItaCoLA: the model answers "No" to every sentence (accuracy 0.158 = share of "unacceptable"
  sentences in the test set: 154 of 975; MCC exactly 0). It only becomes informative if
  adaptation changes this behaviour.
- Smallest differences we can detect between two models (about 2 standard errors of the
  difference): HellaSwag about 1.3 points, ARC-Easy about 2.6 points, XCOPA about 6 points.
  HellaSwag and ARC-Easy are therefore the main Italian task metrics; XCOPA and ItaCoLA are
  secondary.
- A full Italian evaluation takes about 20 minutes on the Mac CPU, so evaluating R1/R2 does not
  need GPU time once their checkpoints are downloaded.

## Contamination notes for Phase 3

- `arc_easy_ita_mp` defines a decontamination query (`Domanda: {question}`); the Italian
  training data must be checked against all four tasks' questions.
- HellaSwag contexts come partly from WikiHow; Italian WikiHow pages can appear in FineWeb2.
- School multiple-choice pages (seen in the FineWeb2-HQ sample) are close to the ARC format.
