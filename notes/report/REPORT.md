# Adapting the MiniPLE 50B model to Italian: replay, unlocking, and where the gain lives

Written from `templates/REPORT.md` (2026-12-03; post hoc run `t_replay` added on 2026-12-10). Every number comes from a file named next to it,
written by a command recorded in `notes/LEDGER.md`.

Team: Matteo Panchetti, William Tossici, Caterina Vespa.

## Question and claim

**Track F, starting condition 1:** continued pretraining of the supplied 50B English checkpoint
(`baselines/50b/final_l3_mix.pt`, 49,999,872,000 inherited training tokens) on Italian, as a new
training stage: model weights only, fresh optimizer and schedule, never `--resume`. The plan was
frozen before the first pilot (`notes/proposal.md`, version 3) with three pre-registered questions:

1. **Replay:** at equal compute, does 10% English replay keep the Italian gain and remove most of
   the English forgetting?
2. **Unlocking:** does adaptation preferentially recover Italian items the 50B already answers in
   English?
3. **Where Italian is learned:** how much of the gain comes from the token tables alone, and how
   much of that is only a change of token frequencies?

**Main results** (one seed each; intervals cover evaluation noise only):

- **Adaptation works.** 1B Italian tokens lower the Italian test loss from 4.2158 to 1.9164 nats per
  token (R1), i.e. from 2.208 to 1.004 bits per byte; Italian benchmarks rise modestly
  (ARC-Easy-ita 0.271 → 0.341, HellaSwag-ita 0.293 → 0.320, XCOPA-it 0.496 → 0.572).
- **Full Italian training forgets English heavily** (English validation CE 2.7963 → 4.4337;
  ARC-Easy 0.584 → 0.326). About 19% of the early English loss increase appears with the
  learning-rate re-warm alone, without Italian data.
- **Question 1, confirmed:** 10% English replay (R2) keeps 99.4% of the Italian gain
  (g = 0.9936) while leaving 30% of the forgetting (f = 0.3007), also on out-of-distribution
  English text.
- **Question 2, "confirmed" by the pre-registered rule, but not shown to be causal unlocking:**
  items known in English recover about 22 points more often than unknown items of equal initial
  Italian difficulty, but a mirror check that should be null is just as large, and the tables-only
  run shows a similar effect with no net Italian gain.
- **Question 3, mostly lexical:** training only the token tables (T, 40% of the parameters) gives
  72.0% of R1's Italian gain, far more than a frequency-only bias (B, 7.9% of T's gain); the
  verdict is close to the 0.7 threshold and T's learning rate was not tuned. T forgets English as
  much as R1.
- **Post hoc, not pre-registered:** adding 10% English replay to tables-only training (`t_replay`)
  removes 82% of T's forgetting and keeps 98.5% of T's Italian gain. The run was chosen after seeing
  the results above and changes none of the three verdicts.

**Primary target:** the course CE target (3.0082 on the frozen English validation) is a
scratch-training target; it does not apply as a success criterion here. The 50B starts below it
(2.7963); after Italian adaptation the English CE measures retention, and every adapted model ends
above it (R2 3.2886). No target crossing is claimed.

## Method

### Models compared

| Name | What | Trainable parameters | Tokens |
|---|---|---:|---:|
| R0 | supplied 50B, no training (control) | 0 | 0 |
| R1 | 100% Italian, all parameters | 146,496,016 | 999,915,520 |
| R2 | 90% Italian / 10% English replay, all parameters | 146,496,016 | 999,915,520 (899,932,160 it + 99,983,360 en) |
| T | 100% Italian, token tables only (`token_embedding`, tied output layer, `ple_embedding`) | 58,720,256 | 999,915,520 |
| B | R0 + one fitted bias on the output logits (frequency control) | 32,768 | 19,998,720 (fit) |

Held fixed between R1, R2 and T: starting weights, total tokens, batch geometry (20 × 4 × 2,048 =
163,840 tokens per step, 6,103 steps), schedule, seed 1337, the order of the Italian documents, and
evaluation. R1 vs R2 changes only the English share; R1 vs T only which parameters train.

**Parameter inventory** (`notes/results/result_json/*.json`): every model has 146,496,016 parameters
(the 50B architecture; tied input/output embedding counted once), 108,748,432 active per token
(the PLE table, 32,768 × 1,152, contributes one row per token). B adds 32,768 bias values. No
auxiliary heads.

### Training

`train_adapt.py` (our adaptation trainer; course `train.py` reused for the model, loaders and
schedule; changes in `notes/training_changes.md`), launched by `scripts/run_adapt.sh`. Muon for
matrices (peak 8e-4) and AdamW for tables and vectors (peak 6e-4), i.e. the 50B's own peak rates
(LR scale 1.0), chosen by the pre-registered rule among three 150M-token pilots at scales 0.25, 0.5
and 1.0 (Italian dev 2.2992 / 2.2182 / 2.1888; ledger rows `pilot_q`, `pilot_h`, `pilot_f`). Linear
warmup over 62 steps (10M tokens), constant to step 4,882, linear decay to 0 over the last 1,221
steps; gradient clipping 1.0; bf16 autocast with fp32 parameters, FlashAttention, `torch.compile`.
Full-vocabulary next-token cross-entropy.

T trains only the tables with AdamW at R1's rate; everything else is frozen. B fits a bias vector on
R0's logits with Adam (lr 1e-2, L2 1e-5, one pass over the first 20M Italian training tokens; on the
Mac, `scripts/frequency_control.py`).

### Data

- **Italian:** FineWeb2 `ita_Latn` (`HuggingFaceFW/fineweb-2`, revision `af9c1333…`), no extra
  quality filter. Train (1,200,001,115 tokens, 997,119 documents) from FineWeb2's train split;
  dev (2,501,360 tokens) and test (5,000,193 tokens) from its test split. Dropped from train: 68
  documents whose URL also appears in FineWeb2's test split, and 6 documents containing HellaSwag-ita
  text (decontamination against all Italian benchmark items; id and exact-text matches were also
  checked and found none). Frozen hashes in `notes/frozen_data.json`;
  details in `notes/data_preparation.md`.
- **English replay:** the next 250M tokens of the course's Ultra-FineWeb L2 stream after the frozen
  validation stream (document-disjoint from it). Very likely already seen by the 50B; not verified.
- **Tokenizer:** the frozen English tokenizer, unchanged. On Italian it needs 2.757 bytes per token
  against 4.668 on English, and splits 56.7% of accented letters across two tokens
  (`notes/tokenizer_stats.md`): 1B Italian tokens hold about as much text as 0.59B English tokens.

### Evaluation

All final numbers come from one Mac CPU fp32 evaluation per model (`scripts/evaluate_all.sh`,
`WITH_TEST=1`), never from the GPU logs (`notes/evaluation_plan.md`):

- Italian test loss (2,441 windows of 2,048 tokens; opened once per final model), Italian dev loss
  (1,221 windows; used for all decisions), English validation CE on the frozen course protocol
  (128 × 2,048), and bits per byte;
- Italian benchmarks, zero-shot (ItaEval subset, `evals/ita_eval/` from RiTA-nlp/ita-eval
  @ `1844a8f`): HellaSwag-ita (`acc_norm`), ARC-Easy-ita (`acc`), XCOPA-it (`acc`), ItaCoLA (`mcc`);
- the course English benchmarks: HellaSwag, ARC-Easy, PIQA, ARC-Challenge;
- per-item results on the twin tasks (same questions in both languages) for questions 1 and 2;
- the frozen prompt set (`notes/fixed_prompts.json`), graded blind by two team members with
  `notes/grading_rubric.md`.

Statistics: paired differences on the same windows, standard error from a block bootstrap (blocks of
10 windows, 10,000 resamples, seed 1234); noise floor N = max(2 · SE, 0.05 nats). Accuracies: exact
McNemar test on the same items; ItaCoLA MCC: paired bootstrap over items. These intervals cover
evaluation noise only. Two 150M-token pilots with the same configuration on different Italian
slices (`pilot_f`, `noise`) give a rough, single-pair reference for training noise.

## Reproduction

- **Code:** training at `bf47a73` (all main runs; `launch.json` of each run), `t_replay` at `ca416c3`. Analyses at the commits
  in each ledger row.
- **Setup:** `docs/SETUP.md`, then `python3 scripts/check_starter.py`,
  `.venv/bin/python -m unittest discover -s tests`, `python3 scripts/verify_artifacts.py
  --checkpoints 50b`. On the GPU: `bash scripts/gpu_setup.sh` (installs, rebuilds the frozen corpora
  and checks them with `scripts/verify_data.py`).
- **Data:** commands in `notes/data_preparation.md`; verify with `python3 scripts/verify_data.py`.
- **Training:** `LR_SCALE=1.0 bash scripts/run_adapt.sh {r1,r2,t,t_replay}` (pilots: `pilot_q`, `pilot_h`,
  `pilot_f`, `noise`, `rewarm`, `tpilot_1x`, `tpilot_2x`). B: `scripts/frequency_control.py fit`, then
  `score` (chain in `runs/b/run_b.sh`).
- **Evaluation:** `WITH_TEST=1 DEVICE=cpu bash scripts/evaluate_all.sh runs/<run>/final.pt runs/eval/<run> <run>`;
  XCOPA/ItaCoLA per item: `scripts/evaluate_items_ita.py`.
- **Generation (frozen prompts):** `.venv/bin/python scripts/fixed_prompts.py --checkpoint
  runs/<run>/final.pt --label <run> --out runs/eval/<run>/fixed_prompts` (also run by
  `evaluate_all.sh`; settings fixed in `notes/fixed_prompts.json`: 40 new tokens, CPU fp32, greedy
  plus temperature 0.7 / top-p 0.9 with seeds 1–3). Blind grading:
  `scripts/blind_prompts.py make`, `merge`, `score` (`notes/blind_grading/README.md`).
- **Loading a checkpoint:** each `final.pt` is a full course-format checkpoint (model and config);
  verify its SHA256 against `result.json`, then e.g. `.venv/bin/python scripts/play_mac.py generate
  --checkpoint runs/r1/final.pt --prompt "La capitale d'Italia è"` (exploration only, not an
  evaluation). B is the 50B plus the fitted bias vector (`bias.pt`, written by `scripts/frequency_control.py fit`), applied by
  `scripts/frequency_control.py score`.
- **Analyses:** `scripts/analyze_replay.py` (Q1), `scripts/analyze_unlocking.py` (Q2),
  `scripts/analyze_question3.py` (Q3), `scripts/analyze_ita_paired.py`,
  `scripts/analyze_token_loss.py`, `scripts/analyze_weight_change.py`, `scripts/plot_curves.py`,
  `scripts/representative_errors.py`, `scripts/arc_ita_audit.py`, `scripts/blind_examples.py`;
  exact commands in the ledger.
- **Hardware:** Vast.ai 1× RTX 3090 24 GB (Day 1: Austria, host power cap 200 W, driver 595.91.07;
  Day 2: Belgium, driver 610.57.04; Day 3, `t_replay` only: Alberta, power cap 300 W, driver
  595.112.07), torch 2.8.0+cu128 (`notes/day{1,2,3}/environment_gpu.txt`).
  Evaluation and B on an Apple M5 Mac.
- **Hashes:** 50B `957249a4…`; R1 `efe65138…`, R2 `1d64f066…`, T `79006da9…` (full hashes in the
  `result.json` files); B's bias `384f665c…`; `t_replay` `91bc2380…` (full hash in
  `notes/results/t_replay_summary.json`; it has no `result.json`). Checkpoints are not in git (`notes/checkpoints/`).
- **Correctness checks:** loading the 50B reproduces the course English CE 2.796270
  (`init-weights-check`, `adapt-50b-step0`); Mac smoke runs of the trainer and a GPU smoke run; unit
  tests for tables-only freezing, replay mixing, resume equivalence and all analyses; frozen data
  re-verified before every launch; checkpoint hashes compared between instance and Mac.

## Results

### Main table (final Mac CPU fp32 evaluation)

| Model | Params total / trainable | Tokens | English CE (target 3.0082) | Target | GPU-hours | Italian test loss | Italian test bits/byte |
|---|---|---:|---:|---|---:|---:|---:|
| R0 (control) | 146.5M / 0 | 0 | 2.7963 | inherited, not a crossing | 0 | 4.2158 | 2.208 |
| R1 | 146.5M / 146.5M | 999.9M | 4.4337 | not reached (retention only) | 5.89 | 1.9164 | 1.004 |
| R2 | 146.5M / 146.5M | 999.9M | 3.2886 | not reached (retention only) | 3.78 | 1.9310 | 1.011 |
| T | 146.5M / 58.7M | 999.9M | 4.3997 | not reached (retention only) | 2.92 | 2.5606 | 1.341 |
| B | 146.5M / 32,768 | 20.0M (fit) | 2.9124 | inherited, not a crossing | 0 (Mac) | 4.0854 | 2.140 |

Sources: `notes/results/{r0,r1,r2,t}_summary.json`, B: ledger row `controlb`. "Not reached" is
the template's status for an English CE above the target; for adapted models it only describes
English retention, since the target is not a success criterion here (see "Primary target"). Peak
VRAM and time to target: not recorded / not applicable. Per-run GPU-hours are wall time of the training process;
R1 ran on a slower host (about 48,000 tok/s against 74,500 for R2 on Day 2), so speeds are not
compared across days.

### Benchmarks (zero-shot)

| Model | HellaSwag-ita | ARC-Easy-ita | XCOPA-it | ItaCoLA MCC | HellaSwag | ARC-Easy | PIQA | ARC-Challenge |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| R0 | 0.2928 | 0.2706 | 0.496 | 0.000 | 0.3904 | 0.5838 | 0.6779 | 0.2782 |
| R1 | 0.3199 | 0.3413 | 0.572 | −0.010 | 0.2819 | 0.3258 | 0.5669 | 0.2287 |
| R2 | 0.3209 | 0.3670 | 0.548 | −0.012 | 0.3057 | 0.4676 | 0.6175 | 0.2389 |
| T | 0.2934 | 0.3013 | 0.502 | −0.021 | 0.3239 | 0.3590 | 0.5805 | 0.2466 |

Raw accuracy (`acc`) or length-normalised accuracy (`acc_norm`) as named in the evaluation
plan (HellaSwag: `acc_norm`; ARC-Challenge: `acc_norm`). Paired tests, item by item
(`notes/results/analysis/question1_replay.json`, `ita_paired.json`):

- Italian: R1 vs R0 is significant on HellaSwag-ita (+0.027, p 7e-7), ARC-Easy-ita (+0.071,
  p 2e-10) and XCOPA-it (+0.076, p 0.003). T vs R0: not significant on HellaSwag-ita and XCOPA-it,
  +0.031 on ARC-Easy-ita (p 0.003). T is below R1 on XCOPA-it (−0.070, p 0.0007).
- ItaCoLA: no pair differs (every 95% interval of the MCC difference contains 0). Accuracy moves a
  lot only because the share of sentences called acceptable changes (R0 0%, R1 96%): a yes/no bias
  shift, not grammatical judgement.
- English: every adapted model is significantly below R0 on HellaSwag and ARC-Easy; R2 is
  significantly above R1 on both (+0.024 and +0.142).

### Curves

`notes/results/curves/curves_tokens.png` (Italian dev and English validation loss against total
tokens) and `curves_ita_tokens.png` (against Italian tokens); GPU bf16 training-log validation on
128 windows, descriptive only. English loss at step 250 (start 2.7996): R1 4.2084, R2 3.4236,
T 3.3288, re-warm run (English data only) 3.0685. R1's English loss peaks at 4.8387 and falls during
the decay; R2's stays near 3.5. Against Italian tokens, R1 and R2 have nearly the same Italian dev
curve in the stable phase (2.137 vs 2.144 at 369M Italian tokens).

### Question 1 (replay): confirmed

`notes/results/analysis/question1_replay.json`. Precondition holds (G(R1) 2.2994, G(R2) 2.2848, SE
about 0.010). Forgetting is measurable: F(R1) 1.6374 ≥ 3 · N_E = 0.15.

| Quantity | Value | 95% interval | Rule |
|---|---:|---|---|
| f = F(R2) / F(R1) | 0.3007 | [0.2923, 0.3101] | ≤ 0.5 |
| g = G(R2) / G(R1) | 0.9936 | [0.9932, 0.9941] | ≥ 0.9 |
| F(R1) − F(R2) | 1.1451 | | > \|D_E\| = 0.0331 |
| F_OOD(R1) − F_OOD(R2), HellaSwag gold endings | 0.2754 nats/byte | SE 0.0011 | > 2 · SE |

All four conditions hold → **confirmed**. Context: R2 sees 10% fewer Italian tokens; at equal Italian
tokens its dev loss is not worse than R1's (training-log diagnostic, rough).

### Question 2 (unlocking): "confirmed" by the rule, not shown to be causal

`notes/results/analysis/unlocking_r1.json`. Items wrong in Italian at R0, split into K (right in
English) and U (wrong in English), compared at equal initial Italian margin (tertiles):

| Task | K / U items | Δ = K − U recovery (R1) | 95% interval |
|---|---|---:|---|
| HellaSwag (decides) | 2,421 / 4,681 | +21.92 points | [+19.75, +24.09] |
| ARC-Easy (supports) | 932 / 801 | +19.23 points | [+15.24, +23.28] |

The pre-registered rule gives **confirmed**. Three checks argue against reading this as causal
unlocking (ledger row `analysis-unlocking`): (1) a mirror check that should be about null under the
unlocking story (items R0 already answers in Italian, kept more often when also right in English)
is as large (R1 +27.47 / +30.10); (2) the tables-only run T shows Δ +12.76 on HellaSwag with no net
Italian HellaSwag gain (0.293 → 0.293); (3) the 150M-token pilots already show Δ about 18. The
simplest reading is that "known in English" marks items that are easier for the model in general,
beyond what the Italian-margin strata capture.

ARC-Easy-ita translation audit (ledger row `arc-ita-audit`, `notes/arc_ita_audit/summary.json`,
PR #31): one team member tagged 50 random items (seed 1234) by hand, without seeing model answers.
5 of 50 are not answerable in Italian because of the translation (0.10, exact 95% interval
[0.033, 0.218]); none is ambiguous in the English original as well. The causes are a reversed
cause and effect, a garbled key term, lost completion blanks (twice, once stating the wrong answer)
and a distractor that becomes defensible. So roughly one Italian ARC-Easy item in ten may have no
single right answer for any model: this caps Italian ARC-Easy accuracy and lowers recovery for K and
U items alike, so it adds noise to the supporting benchmark but does not by itself favour the
unlocking reading. In 19 of 50 items (0.38, a lower bound) the gold answer's key words are cognates
of the English ones, so part of the Italian items can be matched through English spelling. Rough
estimate: one tagger, 50 items.

### Question 3 (where Italian is learned): mostly lexical, rate not tuned

`notes/results/analysis/question3.json` (PR #29).

| Quantity | Value |
|---|---|
| G(R1) / G(T) / G(B) | 2.2994 / 1.6552 / 0.1303 nats |
| G(T) / G(R1) | **0.7198**, 95% [0.7167, 0.7229] (rule: ≥ 0.7) |
| G(T) − G(B) | 1.5248, SE 0.0061 (rule: > N = 0.05) |
| Margin above the 0.7 threshold | 0.046 nats (noise pilots' Italian dev difference 0.0019) |
| T pilots, Italian dev at 150M tokens | 1x 2.9054, 2x 2.8055 (2x better by 0.0999, SE 0.0013) |

Verdict **mostly lexical**, carrying the note that T's learning rate was not tuned (so G(T) is
probably under-estimated). The per-token analysis agrees (`token_loss.json`): R1 and T improve the
same token types in the same proportions (for example 31.8% / 31.7% of the gain from the 100 most
frequent tokens), T less everywhere. **The tables do not protect English:** F(T) 1.6035 against
F(R1) 1.6374 (difference below N), F_OOD(T) 0.3471 against 0.3892; only replay does.

### Post hoc run: replay with the token tables only (`t_replay`)

**Not in the frozen proposal.** T forgets English as much as R1, and replay protects R2; after seeing
this we asked whether replay also protects English when only the tables can change. `t_replay` is T
with R2's data mixture (899,932,160 Italian + 99,983,360 English tokens) and everything else as in T.
The question and the reading rule (question 1's conditions, with T in R1's place) were committed
before the run (`notes/t_replay_plan.md`). The run completes the comparison of replay and trainable
parameters:

| Trainable | Data | Run | Italian test loss | Italian gain G | English CE | Forgetting F |
|---|---|---|---:|---:|---:|---:|
| All parameters | 100% Italian | R1 | 1.9164 | 2.2994 | 4.4337 | 1.6374 |
| All parameters | 10% replay | R2 | 1.9310 | 2.2848 | 3.2886 | 0.4923 |
| Tables only | 100% Italian | T | 2.5606 | 1.6552 | 4.3997 | 1.6035 |
| Tables only | 10% replay | `t_replay` | 2.5860 | 1.6297 | 3.0826 | 0.2864 |

| Condition | Rule | `t_replay` against T | R2 against R1 (question 1) |
|---|---|---:|---:|
| Forgetting ratio | ≤ 0.5 | 0.1786 [0.1707, 0.1880] | 0.3007 [0.2923, 0.3101] |
| Italian gain ratio | ≥ 0.9 | 0.9846 [0.9841, 0.9852] | 0.9936 [0.9932, 0.9941] |
| Forgetting saved | > \|D_E\| = 0.0331 | 1.3171 | 1.1451 |
| F_OOD saved, HellaSwag gold endings (nats/byte) | > 2 · SE | 0.2821 (SE 0.0010) | 0.2754 (SE 0.0011) |

All conditions hold: **replay protects English in the tables too**. `t_replay` has the lowest English
CE of the four 1B-token runs (still above the 3.0082 target, so no crossing), but only 71% of R2's
Italian gain: a different trade-off, not a better model overall. English benchmarks stay closer to R0
than T's (HellaSwag 0.3701, ARC-Easy 0.5295, PIQA 0.6387, ARC-Challenge 0.2773); Italian ones are like
T's (HellaSwag-ita 0.2939, ARC-Easy-ita 0.3009, XCOPA-it 0.510, ItaCoLA MCC 0.010), with no significant
difference from T on HellaSwag-ita and ARC-Easy-ita.

Limits: one seed; T's learning rate, not tuned for the tables; D_E comes from pilots that trained all
parameters; the run is not in the blind grading, which was already closed (it was graded later and
not blind, see Frozen prompts below). Sources:
`notes/day3/README.md`, `notes/results/t_replay_summary.json`, `notes/results/analysis/t_replay_vs_t.json`
(question 1's script, so its key `r1` means T and `r2` means `t_replay`); ledger rows `t_replay`,
`eval-t-replay-final`, `analysis-t-replay`.

### Frozen prompts (qualitative)

Two team members graded the 320 outputs (`notes/grading_rubric.md`) blind: shuffled within each
prompt, random item codes, no model names. They settled the 115 items they disagreed on together
before the key was opened (ledger rows `blind-grading-merge`, `blind-grading-score`;
`notes/blind_grading/scores.json`, PR #32). Agreement before discussion: language 0.981, grammar
0.866, coherence 0.750, loop 0.950; every coherence disagreement was one step apart. Counts are
Italian (48 outputs) / English (32 outputs):

| Model | Target language | Grammar OK | Loop | Mean coherence (1–3) |
|---|---|---|---|---|
| R0 | 23 / 32 | 2 / 32 | 12 / 4 | 1.21 / 2.41 |
| R1 | 48 / 28 | 42 / 15 | 3 / 13 | 2.48 / 1.53 |
| R2 | 48 / 32 | 45 / 30 | 0 / 10 | 2.63 / 1.75 |
| T | 48 / 7 | 19 / 3 | 3 / 8 | 1.60 / 1.44 |
| `t_replay` (post hoc, not blind) | 48 / 24 | 13 / 20 | 6 / 11 | 1.46 / 1.75 |

The generations agree with the losses. R0 answers Italian prompts in Italian only about half the
time and almost never grammatically. R1 and R2 write grammatical, mostly coherent Italian. English
degrades for all adapted models: R1 keeps the language but loses grammar and coherence, and R2
keeps grammar (30 of 32) but is still less coherent than R0 (1.75 against 2.41). T writes Italian
whose grammar is often wrong (19 of 48), and 25 of its 32 English continuations are not entirely
in English, which fits tables that move the vocabulary more than the grammar.
This is a small qualitative check (12 Italian and 8 English prompts, one generation setting), so
only the large differences above should be read; per-item grades, notes and texts are in
`notes/blind_grading/agreed.csv`.

`t_replay` was trained after this grading closed, so its 80 outputs were graded separately on
2026-12-17 with the same rubric and tools, by the same two team members, **not blind** (every row came
from one known model). Agreement before discussion: language 0.975, grammar 0.9125, coherence
0.8375, loop 0.9875; the 18 disagreements were settled by an AI tie-breaker (a Claude subagent) at
the team's request, each with a written reason (`notes/blind_grading/t_replay/README.md`,
`scores.json`; ledger rows `grading-sheets-t-replay`, `grading-t-replay`). Replay keeps it in English
far more often than T (24 against 7 of 32 English continuations), while its Italian grammar stays
low (13 of 48, T 19). Being graded on another day, unblinded, it is only a rough comparison: read the
large English difference, not the Italian one.

Examples, drawn at random after unblinding (2 Italian and 1 English prompt, seed 1234; greedy
output, cut at about 90 characters; agreed grades language / grammar / coherence / loop; full texts
in `notes/blind_grading/examples.md`, ledger row `blind-grading-examples`, PR #32). Greedy decoding
repeats more than sampling, so these show failure modes more than average quality.

| Prompt | Model | Continuation | Grades |
|---|---|---|---|
| *Le principali cause del riscaldamento globale sono* | R0 | dei sistemi di l'internationale, e la sistema de la sistema de la sistema de la sistema … | no / no / 1 / yes |
| | R1 | : - La combustione di combustibili fossili - La combustione di combustibili fossili - … | yes / yes / 1 / yes |
| | R2 | il cambiamento climatico, l’inquinamento atmosferico e l’inquinamento atmosferico. … | yes / yes / 2 / no |
| | T | quelle di una sistemazione di sistemi di sistemi di sistemi di sistemi di sistemi … | yes / yes / 1 / yes |
| *Mi piace la pizza* | R0 | , la piace la pizza, la piace la pizza, la piace la pizza, la piace la pizza, … | yes / no / 1 / yes |
| | R1 | , ma non la pizza. La pizza è una cosa che non si può fare. La pizza è una cosa che … | yes / yes / 2 / no |
| | R2 | , la pizza è una cosa che mi piace molto, ma non mi piace la pizza. La pizza è una … | yes / yes / 2 / no |
| | T | ? Ecco la ricetta per il pomodoro. Il pomodoro è una pianta di pomodoro, pomodoro e … | yes / yes / 2 / no |
| *The capital of France is* | R0 | Paris. The capital of the United States is Washington. The capital of the United Kingdom … | yes / yes / 2 / no |
| | R1 | a place where the people are able to find themselves and to share their experiences. … | yes / yes / 2 / no |
| | R2 | the capital of the French Revolution. The capital of France is the capital of the … | yes / yes / 1 / yes |
| | T | aperta a tutti i giorni Il 20 gennaio 2019, il 20 settembre, il 20 settembre, il | no / no / 1 / no |

Only R0 still knows that the capital of France is Paris; all three adapted models lose this fact
in the greedy output, and T continues the English prompt in Italian. On Italian prompts R0 mixes
languages and breaks agreement ("la sistema"), while the adapted models write correct Italian that
often repeats itself or drifts off topic.

## Interpretation

- **What the ablations establish.** Replay is the only intervention that protects English: at equal
  compute it removes about 70% of the forgetting for a 0.6% loss of Italian gain. Restricting
  training to the tables does not protect English, because the tied embedding is shared by both
  languages and its Italian updates move English predictions too. Most of the Italian loss gain is
  reachable through the token tables, which is plausible given the tokenizer: Italian text is cut
  into English-shaped pieces (2.37 tokens per word, accented letters split), and much of the gain is
  in frequent tokens and word pieces. The post hoc run `t_replay` agrees: the same tables keep most of
  the English once 10% of the training data is English, which suggests that T's forgetting comes
  mostly from training them on Italian alone.
- **Alternative explanations.** (1) The learning-rate re-warm alone explains about 19% of R1's early
  English loss increase (`rewarm`), so not all forgetting is caused by Italian. (2) R2 sees 10% fewer
  Italian tokens; the curves show this costs little. (3) T's rate was R1's; the T pilots show a
  higher rate helps, so question 3's ratio is a lower bound under this budget. (4) The adapted
  models' weight change is large (per-layer relative change of the matrices about 1.0 for R1,
  `weight_change_r1.json`), explained by Muon's fixed-size steps at the re-warmed peak rate (ledger
  `weight-check`); a lower rate might forget less, but the pilot rule chose the highest one on
  Italian dev loss.
- **Effect size against variability.** Evaluation-noise intervals are narrow (loss SE about 0.01
  nats), far below the effects. Training noise is known only from one pilot pair: Italian dev
  difference 0.0019, English difference 0.033 nats. Single seed: every comparison is preliminary.
- **Representative failures** (`notes/results/analysis/representative_errors.md`, PR #28; examples
  drawn at random): R0 answers Italian multiple choice largely by picking the shortest option
  (ARC-Easy-ita 60.0% shortest picks, gold 24.9%; XCOPA-it 78.2%, gold 49.2%); adaptation reduces
  this (R1 45.3% / 68.4%). In English the reverse happens: R1's shortest-pick rate rises from 38.0%
  to 45.3%, and R1 loses 777 ARC-Easy items R0 knew, of which R2 keeps 450. ItaCoLA flips from "No"
  to everything (R0) to "Sì" to almost everything (R1). On HellaSwag-ita, R1 gains 1,627 items but
  loses 1,355.
- **Negative results.** ItaCoLA shows no acceptability signal for any model. T has no net
  HellaSwag-ita gain despite a large loss gain. Question 2's effect is not specific to unlocking.

## Cost and limitations

- **GPU:** about 26.5 GPU-hours of billed instance time out of a 30 h cap: 22.70 for the
  pre-registered work (session 0: 1.30; Day 1: 10.35; Day 2: 11.05; this is the project total in the
  `result.json` files) and about 3.8 for the post hoc run (Day 3), including setup, pilots, one refused
  start, idle and copy time. Training runs:
  pilots 0.94 + 0.88 + 0.87 + 0.87 (Day 1) and 0.65 + 0.58 (Day 2 repeats), R1 5.89, R2 3.78, T 2.92,
  re-warm 0.16, T pilots 0.44 + 0.44, `t_replay` 3.04.
- **Money:** 8.89 $ of the 10 $ cap: 7.64 $ up to Day 2 and 1.25 $ for Day 3 (credit 2.36 → 1.11 $,
  ledger row `t_replay`). Up to Day 2 (ledger row `cost-reconcile`; 10 $ deposited in two 5 $ top-ups;
  2.36 $ left on 2026-12-03), the per-session credit drops recorded at the time add up to 7.63 $
  (session 0 0.30, Day 1 2.68, Day 2 4.65), plus 0.01 $ charged after Day 2. At the listed GPU prices
  the instance time costs 5.46 $ (1.30 h × 0.217 + 21.40 h × 0.242); the other 2.18 $ (session 0
  0.02, Day 1 0.18, Day 2 1.98) is charges outside the listed hourly price (storage, bandwidth or
  other), not broken down because the Vast.ai billing page was not itemised here. The GPU-hours
  above come from the recorded rent and destroy times, not from the bill.
- **Mac:** data preparation (Italian 14.7 min, replay 3.5 min), B's fit (76 min on MPS) and every
  final evaluation (about 2 h per model on CPU).
- **Inherited:** 49,999,872,000 tokens of 50B pretraining; adapted models are not comparable with
  scratch tracks on sample efficiency.
- **No interruptions or replayed steps** in the main runs. Failed attempts are kept in
  `notes/day2/failed_attempts/` and the ledger.
- **Scope:** one seed per configuration; decisions on Italian dev only, test opened once per final
  model; benchmarks zero-shot and two of them machine-translated (ARC-Easy-ita, HellaSwag-ita);
  replay data likely seen by the 50B; one untuned configuration for B; peak GPU memory not logged.
- **Next experiment:** a seed repeat of R1 and R2 (or of R2 and T at a tuned table rate) would
  measure training noise directly, the largest uncertainty behind questions 1 and 3. An R3 with
  15–20% English replay was discussed and not run (post hoc, little budget left); it would map how
  much more English protection a larger replay share buys.

## Artifact index and references

- **Plan and log:** `notes/proposal.md` (v3, frozen), `notes/LEDGER.md`, `notes/evaluation_plan.md`,
  `notes/training_changes.md`, `notes/t_replay_plan.md` (post hoc run), `notes/day1/`, `notes/day2/`,
  `notes/day3/`, `notes/session0/`.
- **Data:** `notes/data_preparation.md`, `notes/frozen_data.json`, `notes/tokenizer_stats.md`,
  `notes/benchmark_ita.md`.
- **Results:** `notes/results/{r0,r1,r2,t,t_replay,pilot_f,noise}_summary.json`, `controlb_fit.json`,
  `notes/results/analysis/` (question 1–3, unlocking, token loss, weight change, paired Italian
  tests, representative errors), `notes/results/curves/`, `notes/results/result_json/`.
- **Training logs:** `notes/day1/<run>/`, `notes/day2/<run>/` and `notes/day3/t_replay/` (`metrics.jsonl`, `train.log`,
  `launch.json`).
- **Qualitative evaluation:** `notes/fixed_prompts.json` (frozen prompts and settings),
  `notes/grading_rubric.md`, `notes/blind_grading/` (both graders' sheets, `agreed.csv`, `key.json`,
  `scores.json`, `examples.md`).
- **Benchmark audit:** `notes/arc_ita_audit/` (rules, filled sheet, `summary.json`).
- **Checkpoints:** R1, R2, T `final.pt` and B's `bias.pt`, unchanged, in the shared folder
  <https://drive.google.com/drive/folders/1ARjYg0n91YuLYgnYftPC6ngX3ipivFVV>; file list, `SHA256SUMS` and loading commands in `notes/checkpoints/` (hashes also in
  `result.json`). The base 50B comes from the course release.
- **Full evaluation outputs:** `runs_eval.zip` in the same shared folder (the `runs/eval/` folder
  the analysis scripts read: benchmark JSON, per-item answers, per-window losses, generations,
  logs); contents and hashes in `notes/checkpoints/EVAL_OUTPUTS.md`.
- **Post hoc run:** `t_replay_final.pt` and `runs_eval_t_replay.zip` (its evaluation outputs) in the same
  shared folder.
- **Sources:** FineWeb2 (`HuggingFaceFW/fineweb-2` @ `af9c1333…`, ODC-By 1.0); ItaEval
  (Attanasio et al., CLiC-it 2024; task files from RiTA-nlp/ita-eval @ `1844a8f`); XCOPA
  (`cambridgeltl/xcopa` @ `042f7895…`); ItaCoLA (`gsarti/itacola`, parquet conversion
  @ `e4130d4f…`); lm-evaluation-harness @ `d6de816`; the course MiniPLE code and checkpoints.
