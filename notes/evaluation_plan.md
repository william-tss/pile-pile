# Evaluation plan (Phase 4, frozen on 2026-11-25)

Fixed before any adaptation run. Changes after training starts are logged in `notes/LEDGER.md`
with date and reason. The hypothesis and its falsification thresholds belong to the proposal
(Phase 6), which uses the metrics defined here.

**Change on 2026-11-28 (proposal version 3, before any adaptation run):** R3 is dropped; T, the
frequency control B, the noise pilots and the re-warm check are added; final evaluation of all
models on the Mac CPU in fp32 (GPU bf16 only as a fallback, for all models); paired comparisons
replace the unpaired rule; an out-of-distribution English loss is added; question 2 compares K and U
at equal initial margin. The success criteria are in `notes/proposal.md`; the lines below are
updated to match it.

## Models

- **R0**: the original 50B checkpoint (`baselines/50b/final_l3_mix.pt`, sha256 `957249a4…`).
- **R1**: adapted with 100% Italian. **R2**: adapted with 10% English replay. **T**: 100% Italian,
  token tables only.
- **B**: R0 plus a fitted output bias (frequency control); Italian test and English validation loss
  only, with its own script.
- Pilots (learning-rate choice, noise pilots, re-warm check) are evaluated on the dev set, the
  English validation and, for the noise pilots, the Italian twin tasks; never on the test split.

## One command

```bash
bash scripts/evaluate_all.sh CHECKPOINT OUT_DIR LABEL              # development: dev set only
WITH_TEST=1 DEVICE=cpu bash scripts/evaluate_all.sh CHECKPOINT OUT_DIR LABEL  # final evaluation (Phase 8)
LIMIT=20 bash scripts/evaluate_all.sh CHECKPOINT OUT_DIR LABEL     # quick check, NOT reportable
```

It writes one JSON per step and `summary.json` (with the checkpoint sha256, git commit, device,
dtype, and a `reportable` flag that is false when `LIMIT` is set). Step 7 writes `items_<task>.jsonl`
for the twin tasks; the analysis of research question 2 is pre-registered in
`scripts/analyze_unlocking.py` (proposal v3: groups, strata by R0's Italian margin, stratified delta with
bootstrap intervals, verdict rule, dose-response, transitions, gap closure, noise references).

## Metrics

| Role | Metric | Tool | Data |
|---|---|---|---|
| **Primary: Italian** | loss (nats/token) and bits per byte | `scripts/evaluate_loss_ita.py` | Italian **test** split of `data/ita_v2`, all 2,441 windows of 2,048 tokens — final evaluation only |
| **Primary: English retention** | validation loss, course protocol | `scripts/evaluate_loss.py` | frozen `val_l2.bin`, 128 × 2,048 |
| **Primary: Italian tasks** | HellaSwag-ita `acc_norm`, ARC-Easy-ita `acc` | `scripts/evaluate_ita.py` | pinned evaluation splits (10,042 and 2,376 items) |
| Secondary: Italian tasks | XCOPA-it `acc`, ItaCoLA `mcc` | `scripts/evaluate_ita.py` | 500 and 975 items |
| Secondary: English tasks | HellaSwag `acc_norm`, ARC-Easy `acc`, PIQA `acc` (ARC-Challenge reported, at chance for the 50B) | `scripts/evaluate.py` | course benchmark revisions |
| Secondary: cross-language | bits per byte of the Italian dev/test and of the English validation | `scripts/evaluate_loss_ita.py` | as above |
| Qualitative | 20 frozen prompts, graded blind with `notes/grading_rubric.md` | `scripts/fixed_prompts.py` | `notes/fixed_prompts.json` |
| Research question 2 | per-item correctness on the twin tasks (ARC-Easy `acc`, HellaSwag `acc_norm`, English and Italian); recovery of "known" vs "unknown" items and gap closure | `scripts/evaluate_items.py`, then `scripts/analyze_unlocking.py R0_DIR RUN_DIR` | same pinned splits as above |

Why these: the Italian test loss measures Italian language modelling on held-out FineWeb2 text;
the English validation loss measures forgetting with the course's own protocol; HellaSwag-ita
and ARC-Easy-ita are the only Italian tasks with enough items and a 50B score above chance
(`notes/benchmark_ita.md`), and they have English twins, so the same items can be compared in
both languages. Bits per byte compare languages despite the tokenizer cost (Italian needs about
1.7× more tokens for the same text).

## What is used for decisions

- **Dev only**: learning-rate choice from the pilots, monitoring during runs (`train_adapt.py`
  evaluates the first 128 dev windows and the English validation every `--eval-interval` steps),
  any stopping decision.
- **Test**: opened once per model at the end, with `WITH_TEST=1`. Never used to choose anything.
- Benchmarks with `LIMIT` are smoke tests and never reported.

## Comparability

- All final numbers of R0, R1, R2 and T come from the **same machine, device and dtype**: the Mac
  CPU in fp32 (`DEVICE=cpu`; all on the GPU in bf16 only as a fallback). Numbers from different setups are not mixed in
  one table: for example the 50B English validation loss is 2.796270 on the Mac CPU in fp32 and
  2.799718 in the GPU training log in bf16.
- Zero-shot for every benchmark (as the course's English evaluation); scores are not comparable
  with the official ItaEval leaderboard (`notes/benchmark_ita.md`).
- One seed per run: every comparison is labelled preliminary.

## Significance

- Benchmarks: paired, item by item: McNemar's exact test for accuracies, paired bootstrap over
  items (10,000 resamples) for ItaCoLA `mcc`; significant at p < 0.05.
- Losses: per-window losses of both models on the same windows; standard error of the mean
  difference from a block bootstrap over blocks of 10 consecutive windows (10,000 resamples). These
  intervals cover evaluation noise only; the noise pilots give a rough reference for training noise.
- Noise floor of a loss effect: max(2 · SE, 0.05 nats); details and verdict rules in
  `notes/proposal.md`.
- Tools: `scripts/evaluate_loss_ita.py` writes the loss of every window (`window_losses`) next to
  the mean; `scripts/paired_stats.py REFERENCE.json OTHER.json` gives the paired difference, its
  block-bootstrap SE and 95% interval. `scripts/evaluate_items.py` writes, per item, the
  log-likelihood of every choice, the margin (`margin_acc`, `margin_acc_norm`, `margin`) and
  `gold_nats_per_byte`; the English HellaSwag mean of the latter is the out-of-distribution English
  loss F_OOD of the proposal.
- XCOPA-it and ItaCoLA: `scripts/evaluate_items_ita.py` writes their per-item results (the
  aggregate `itaeval.json` has none); `scripts/analyze_ita_paired.py --runs r0=... r1=... --out
  ...` runs McNemar on XCOPA-it accuracy and the paired MCC bootstrap on ItaCoLA for every pair
  (results: `notes/results/analysis/ita_paired.json`, ledger row `ita-paired`).
- Question 1 (replay): `scripts/analyze_replay.py --r0 runs/eval/r0 --r1 runs/eval/r1 --r2
  runs/eval/r2 --t runs/eval/t --pilots runs/eval/pilot_f runs/eval/noise --curves
  runs/r1/metrics.jsonl runs/r2/metrics.jsonl --out ...` applies the verdict rule, with McNemar
  tests (exploratory) and the Italian-tokens diagnostic. Its F_OOD interval resamples HellaSwag
  source clusters (items sharing the key part before `|`), since items from one source are not
  independent.

## Reference numbers for R0 (development, Mac)

| Measure | Value | Setup |
|---|---:|---|
| English validation loss (course protocol) | 2.796270 | CPU fp32 |
| English validation bits per byte (128 × 2,048) | 0.8554 | CPU fp32 |
| Italian dev loss, first 128 windows | 4.189227 | CPU fp32 |
| Italian dev bits per byte, first 128 windows | 2.2034 | CPU fp32 |
| Italian dev loss / bits per byte, all 1,221 windows | 4.2222 / 2.2187 | MPS fp32 (`runs/eval/r0_limit20`) |
| English validation loss (course protocol) | 2.796290 | MPS fp32 (same run; 2e-5 from CPU) |
| HellaSwag-ita `acc_norm` / ARC-Easy-ita `acc` / XCOPA-it `acc` / ItaCoLA `mcc` | 0.293 / 0.271 / 0.496 / 0.000 | CPU fp32 (`notes/benchmark_ita.md`) |
| English HellaSwag `acc_norm` / ARC-Easy `acc` / PIQA `acc` / ARC-Challenge `acc_norm` | 0.392 / 0.584 / 0.680 / 0.276 | GPU (`baselines/50b/evaluation.json`) |

The final R0 row is measured again with `WITH_TEST=1` on the same setup as R1 and R2.

### Final R0 (Mac CPU fp32, 2026-11-28)

Measured with `caffeinate -i env WITH_TEST=1 DEVICE=cpu bash scripts/evaluate_all.sh
baselines/50b/final_l3_mix.pt runs/eval/r0 "R0 50B original"` at commit `a859f0f` (clean tree),
torch 2.8.0, lm-eval 0.4.14.dev0; 2 h 04 min in total. Copies of the summaries are in
`notes/results/r0_summary.json` and `notes/results/r0_items_summary.json`. Standard errors of the
losses come from the block bootstrap of `scripts/paired_stats.py` (defaults).

| Measure | Value | Block-bootstrap SE |
|---|---:|---:|
| English validation loss (course protocol, 128 × 2,048) | 2.796270 | 0.031 |
| English validation bits per byte | 0.8554 | – |
| Italian dev loss / bits per byte (1,221 windows; first 128 average 4.189227) | 4.222192 / 2.2187 | 0.015 |
| Italian test loss / bits per byte (2,441 windows) | 4.215755 / 2.2082 | 0.0094 |
| HellaSwag-ita `acc_norm` / ARC-Easy-ita `acc` / XCOPA-it `acc` / ItaCoLA `mcc` | 0.2928 / 0.2706 / 0.496 / 0.000 | – |
| English HellaSwag `acc_norm` / ARC-Easy `acc` / PIQA `acc` / ARC-Challenge `acc_norm` | 0.3904 / 0.5838 / 0.6779 / 0.2782 | – |
| English HellaSwag / ARC-Easy gold-answer nats per byte (F_OOD inputs) | 0.6269 / 0.6942 | – |

Question 2 item groups at R0 (all items aligned between English and Italian):

| Task | Items | K (EN right, IT wrong) | U (both wrong) | both right | IT right only |
|---|---:|---:|---:|---:|---:|
| ARC-Easy | 2,376 | 932 | 801 | 455 | 188 |
| HellaSwag | 10,042 | 2,421 | 4,681 | 1,499 | 1,441 |

The English benchmark scores differ from the GPU bf16 reference above by at most 0.002, which is
expected from the different dtype.

## Planned analyses (scripts written before training, 2026-11-28)

Run on the Mac after the final checkpoints are downloaded; none needs the GPU.

```bash
# which Italian tokens get easier (all 1,221 dev windows; reference first)
.venv/bin/python scripts/analyze_token_loss.py baselines/50b/final_l3_mix.pt runs/r1/final.pt runs/r2/final.pt \
    runs/t/final.pt --labels R0 R1 R2 T --out runs/analysis/token_loss.json
# forgetting curves (PNG + CSV with the underlying numbers)
.venv/bin/python scripts/plot_curves.py runs/r1 runs/r2 runs/t --labels R1 R2 T --out runs/analysis/curves
# where the model changes
.venv/bin/python scripts/analyze_weight_change.py baselines/50b/final_l3_mix.pt runs/r1/final.pt \
    --out runs/analysis/weight_change_r1.json   # and the same for r2, t
# question 2 (from the final evaluation directories)
.venv/bin/python scripts/analyze_unlocking.py runs/eval/r0 runs/eval/r1 --noise runs/eval/pilot_f runs/eval/noise \
    --out runs/eval/r1/unlocking.json
```

- `analyze_token_loss.py`: per-token full-vocabulary loss on the dev windows (its overall mean
  equals `evaluate_loss_ita.py`: 4.189228 vs 4.189227 for the 50B on 128 windows, CPU fp32),
  grouped into byte fragments (tokens that are not valid UTF-8 alone), all tokens of words with
  an accented letter, all tokens of Italian function words (word-level, because the tokenizer
  splits 36 of the 69 listed words, e.g. "della" → " d" + "ella", "una" → " un" + "a"; and even
  "più", "così", "perciò" end in two single-byte halves of the accented letter), and frequency
  bands from the first 100M Italian training tokens. Reports mean loss change and share of the
  total reduction per category.
- `plot_curves.py`: Italian dev and English validation loss at every evaluation against training
  tokens, with warmup end and decay start marked.
- `analyze_weight_change.py`: relative Frobenius change per parameter, per group (tables,
  attention, MLP, PLE blocks, PLE context, norms and sinks) and per layer.

Smoke tests on the Mac mini-runs (not results): the tables-only mini-run shows a change of exactly
0 outside the tables; group sizes add up to 146,496,016 parameters.
