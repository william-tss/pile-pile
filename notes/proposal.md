# Experiment proposal (version 3, 2026-11-28)

Filled from `templates/PROPOSAL.md`. Version 1 (2026-11-27) and version 2 (2026-11-28) were each
reviewed by two independent reviewers (a Claude subagent and Antigravity); this version applies the
agreed corrections of both rounds (tables at the end). It is frozen through a pull request before
the first learning-rate pilot. GPU session 0 (2026-11-30) is a hardware check only (setup, data
regeneration, a 30-step smoke run that is not a result), so it may happen before the freeze. Any
later change is written in `notes/LEDGER.md` and here, with date and reason.

- **Team / authors:** Matteo Panchetti, William Tossici, Caterina Vespa.

- **Primary track:** F, starting condition 1: continued pretraining of the supplied 50B English
  base model on Italian, with a new optimizer and schedule.

- **Research questions:**
  1. **Replay (primary).** At equal compute (same steps and total tokens), how does a 10% share of
     English replay change the Italian gain and the English forgetting when the 50B is adapted to
     Italian, both on English text like the replay and on different English text?
  2. **Unlocking.** On the same questions the 50B answers 58.4% of ARC-Easy in English but 27.1% in
     Italian. Does Italian adaptation preferentially *unlock* knowledge the model already shows in
     English, beyond what the items' difficulty explains, or does it improve items regardless of
     whether they were known in English?
  3. **Where Italian is learned.** MiniPLE has token-indexed lookup tables (the input/output
     embedding and the per-layer embeddings, PLE: 58,720,256 parameters, 40.1% of the model). How
     much of the Italian gain can be obtained by training only these tables with the transformer
     frozen, how much of that is just re-weighting token frequencies, and does it forget less
     English?

- **Hypotheses and mechanisms:**
  1. Training only on Italian moves the weights towards Italian statistics and away from English
     ones, so English loss rises ("forgetting"). Mixing 10% of English text from the 50B's own
     training distribution keeps a gradient signal that holds the English solution in place, so it
     should reduce forgetting at a small cost in Italian (R2 also sees 10% fewer Italian tokens).
     Part of the forgetting may come from re-warming the learning rate rather than from Italian;
     the re-warm check (below) measures that part.
  2. Part of the Italian task deficit is a language barrier, not missing knowledge: among items the
     50B gets wrong in Italian, those it answers correctly in English are more likely to become
     correct after adaptation than items of the *same initial Italian difficulty* that it also gets
     wrong in English, and more so the more confident it was in English.
  3. Much of the Italian gain comes from the token tables (Italian word pieces, accented-letter
     fragments, per-layer token memory), but not all of it (agreement, word order and register need
     the transformer). Part of what the tables learn is only a shift of token frequencies, which a
     single bias vector on R0's output can already capture. Freezing the transformer should limit
     English forgetting, but not remove it, because the input/output embedding is shared by both
     languages.

- **Primary metrics and exact success criteria.** R0 is the original 50B. All numbers below come
  from the final evaluation (`notes/evaluation_plan.md`), every model on the same machine and dtype:
  the Mac CPU in fp32 (`DEVICE=cpu`; the GPU in bf16 only as a fallback, then for all models).
  - Italian gain G(run) = Italian test loss of R0 − Italian test loss of the run (nats/token, all
    2,441 test windows of 2,048 tokens).
  - English forgetting F(run) = English validation loss of the run − that of R0 (course protocol,
    128 × 2,048 tokens; same distribution as the replay, different documents).
  - Out-of-distribution English forgetting F_OOD(run): change from R0 of the mean negative
    log-likelihood per byte of the correct endings of English HellaSwag (10,042 items, WikiHow and
    ActivityNet text) given their contexts, from the per-item log-likelihoods that
    `scripts/evaluate_items.py` saves anyway.
  - **Paired uncertainty of a loss difference:** the same windows (or items) are scored by both
    models; the standard error SE of the mean difference comes from a block bootstrap over
    consecutive windows (blocks of 10 windows, 10,000 resamples), because neighbouring windows can
    come from the same document. Intervals from it cover **evaluation noise only**, not training
    noise, and are labelled so.
  - **Noise floor** of an effect: N = max(2 · SE, 0.05 nats). An effect below N is reported as "not
    measurable". The noise pilots (below) give a separate, rough reference for training noise: the
    difference D between two runs that differ only in the Italian data slice. It is a single pair
    (one degree of freedom), so it is reported and used as an extra condition where stated, never
    as the only floor.
  - Benchmarks compared **item by item**: accuracies with McNemar's exact test on the same items,
    ItaCoLA `mcc` with a paired bootstrap over items (10,000 resamples); significant at p < 0.05.

  **Precondition for all questions, adaptation works:** G(R1) > N and G(R2) > N on the Italian test
  loss. Italian benchmarks are secondary here (ARC-Easy-ita starts near chance and may not move).
  If the precondition fails, the report states that adaptation did not improve Italian at this
  budget, gives all measured numbers and the training curves, and does not compute the verdicts.

  **Question 1 (replay):**
  1. *Forgetting is measurable:* F(R1) ≥ 3 · N_E (N_E: noise floor of the English difference). If
     not, question 1 is answered as "no clearly measurable forgetting at this budget with this
     schedule" (a result in itself); F(R1) − F(R2) is reported with its SE instead of ratios.
  2. Ratios f = F(R2) / F(R1) and g = G(R2) / G(R1), each with a 95% interval (evaluation noise
     only, paired block bootstrap).
  3. *Confirmed* if f ≤ 0.5 **and** g ≥ 0.9 **and** F(R1) − F(R2) > |D_E| (larger than the English
     difference between the two noise pilots) **and** F_OOD(R1) − F_OOD(R2) > 2 · its SE (replay
     also protects English text unlike the replay).
  4. *Partially supported, in-distribution only* if the first three conditions hold but not the
     out-of-distribution one: replay protects English text like itself, not English in general.
  5. *Refuted* if f > 0.8 **or** g < 0.8.
  6. Otherwise *partially supported*, reported with the measured ratios and intervals.
  7. Reported, not part of the verdict: English benchmarks (HellaSwag, ARC-Easy, PIQA) of R1 and R2
     against R0 and against each other (McNemar); Italian dev loss against *Italian tokens seen*
     from the training curves, to separate the effect of replay from that of seeing fewer Italian
     tokens.

  **Question 2 (unlocking),** confirmatory on R1, the same items in English and Italian.
  **HellaSwag (`acc_norm`, 10,042 items) decides**; ARC-Easy (`acc`, 2,376 items) is supporting
  evidence, because its groups are too small for a decisive interval.
  - Item groups defined on R0: K = correct in English, wrong in Italian ("known"); U = wrong in both
    ("unknown"); both groups are wrong in Italian at R0.
  - *Margin* of an item for a model: score of the correct answer − best score of a wrong answer, with
    the score that the task's metric uses in lm-evaluation-harness: the summed log-likelihood of
    the answer for `acc`, the log-likelihood divided by the answer's length in characters for
    `acc_norm`. `evaluate_items.py` stores the per-choice log-likelihoods and checks that the
    recomputed `acc` / `acc_norm` equal lm-eval's.
  - The K items are expected to be easier, so the comparison is made **at equal initial Italian
    margin**: within each task, K ∪ U items are split into three strata by R0's Italian margin
    (tertiles), and the statistic is Δ = the K − U difference in recovery rate (share answered
    correctly in Italian by R1), averaged over strata weighted by stratum size, with intervals from a
    bootstrap over items within strata. R0's Italian margins are noisy (both tasks start near the
    25% chance level), so this adjustment is partial; and some K items are lucky English guesses,
    which pulls Δ towards 0. Both limits are stated next to the result.
  - *Confirmed* if on HellaSwag Δ ≥ 5 percentage points and its 95% interval excludes 0, and on
    ARC-Easy Δ is not significantly negative.
  - *Refuted* if on HellaSwag the 90% interval of Δ lies within ±5 points (no meaningful
    unlocking); *refuted, reversed* if on HellaSwag Δ is significantly negative.
  - Otherwise *inconclusive*.
  - Pre-registered supporting check, **dose-response**: within K, the same stratified comparison
    with U for each tertile of R0's *English* margin. If unlocking is real, Δ should grow with English
    confidence; reported as the three values with intervals.
  - Reported alongside, descriptive: the full transition table (all four R0 → R1 combinations for
    each group, including correct answers that become wrong), the gap closure C = (Italian score of
    R1 − Italian score of R0) / (English score of R0 − Italian score of R0), the unadjusted
    recovery rates, and two **noise references** from the noise pilots: the share of items on which
    they disagree (how many items change answer without any systematic difference), and Δ computed
    for each of them (how much Δ moves with the data sample).
  - *Transfer or replacement?* For K items recovered in Italian, the share that R1 still answers
    correctly in English (descriptive).
  - R2 and T: same analysis, descriptive only.

  **Question 3 (where Italian is learned),** run T (tables only, below):
  - *frequency control* B: R0 plus one bias vector of 32,768 values added to its output logits,
    fitted on the first 20M tokens of the Italian train split by minimising cross-entropy with Adam
    (one pass, a small L2 penalty so rare tokens do not get extreme values; all model weights
    fixed). B is scored by its own loss-only script on the Italian test and the English validation
    (G(B), F(B)); it is not a checkpoint and does not go through the benchmark tools;
  - *mostly lexical* if G(T) ≥ 0.7 · G(R1) **and** G(T) − G(B) > N (the tables learn more than
    frequencies); *needs the transformer* if G(T) < 0.3 · G(R1); otherwise intermediate;
  - T uses the learning rate chosen for full training (R1), including for the tied output layer, and
    its gradient clipping acts on the table gradients alone; if that rate is too low for tables-only
    training, G(T) is under-estimated, so the verdict is "under R1's learning rate" unless the
    optional T pilots (below) have been run;
  - forgetting F(T) and F_OOD(T) reported against R1 and R2, with the same noise floor.

  Ratios relative to R1 keep the criteria independent of the absolute size of the effects.
  Benchmarks and bits per byte are secondary evidence, except where a criterion above names them.

- **Control and treatments:**
  - R0: original 50B, no training (control for all questions).
  - R1: 100% Italian, 1B tokens, all parameters trained.
  - R2: 90% Italian / 10% English replay, 1B tokens, all parameters trained.
  - T: 100% Italian, 1B tokens, **only the token tables trained** (`token_embedding.weight`,
    `ple_embedding.weight`); every other parameter frozen, including the PLE context projection and
    all norms. Tables use AdamW as in R1 (same peak learning rate, betas, eps 1e-8, no weight
    decay); a plain `torch.optim.AdamW` is used because the course MuonAdamW requires a Muon group.
  - B: frequency control for question 3 (above); no GPU training, fitted on the Mac.
  - Held fixed: starting weights, total tokens, batch geometry, schedule, seed, the order of the
    Italian documents (R2 reads the first 90% of R1's Italian stream; T reads exactly R1's), and
    evaluation. R1 vs R2: only the English share changes. R1 vs T: only which parameters train.
  - The former optional R3 (25% English) is dropped: spare budget goes to the noise pilot, the
    re-warm check and the optional T pilots.

- **Parameters:** 146,496,016 total, all active, no auxiliary heads. Trainable: 146,496,016 in R1
  and R2; 58,720,256 (40.1%) in T; 32,768 in B. Peak VRAM: to measure in GPU session 0
  (2026-11-30) with the course batch geometry (micro-batch 20, sequence 2,048), designed for a
  24 GB 3090.

- **Starting checkpoint and inherited budget:** `baselines/50b/final_l3_mix.pt`, sha256
  `957249a427b31e4237063cdc70d789551da6971c3da106a27a8c623d043a7898`, 305,175 completed steps,
  49,999,872,000 training tokens (Ultra-FineWeb L2/L3, seed 1337). Only its weights are loaded
  (`--init-weights`), never `--resume`; fresh optimizer and schedule; seed of the new stage 1337.

- **Data, tokenizer, splits, mixture, repeat exposure:**
  - Italian: `data/ita_v2` from FineWeb2 `ita_Latn` @ `af9c133`, no extra quality filters; train
    1,200,001,115 tokens (FineWeb2 train split, row groups shuffled, so any slice has the same
    distribution), dev 2,501,360 and test 5,000,193 tokens (FineWeb2 test split),
    document-disjoint, decontaminated against the four Italian evaluation tasks
    (`notes/data_preparation.md`, sha256 there and in `notes/frozen_data.json`).
  - English replay: `data/eng_replay_v1/stage1_l2.bin`, 250,000,001 tokens of Ultra-FineWeb L2 @
    `02c8564` after the frozen validation (course `prepare_data.py`). Same distribution as the
    English validation set, different documents.
  - Tokenizer: the frozen course tokenizer (Italian costs about 1.7× the tokens of English per byte;
    57% of accented letters are split across tokens, `notes/tokenizer_stats.md`).
  - Mixture: deterministic per micro-batch (`train_adapt.py --replay`), exact share.
  - Repeat exposure: none within our stage (enforced by `train_adapt.py`). The English replay is
    very likely text the 50B already saw once (not verified).

- **Training token budget, evaluation grid, learning-rate schedule:**
  - 1B tokens per run: 6,103 steps × 163,840 tokens (micro-batch 20 × 2,048 × accumulation 4),
    scheduled 999,915,520 tokens. R2: 899,932,160 Italian + 99,983,360 English.
  - Fallback: if the throughput measured on 2026-11-30 would make one run longer than about 5 h,
    R1, R2 and T all use 500M tokens (3,051 steps), and the pilots 75M tokens; never different
    budgets between R1, R2 and T.
  - Schedule (WSD): linear warmup over 10M tokens (62 steps, about 1% of the run), constant peak,
    linear decay to zero over the last 20% of the steps. Full-vocabulary softmax.
  - Peak learning rates: chosen by the pilots below, the same for R1, R2 and T.
  - Evaluation during training: every 250 steps and at step 0, Italian dev (first 128 windows) and
    English validation, both 128 × 2,048 tokens. Model-only snapshots at 25%, 50% and 75% of the
    steps (disk only), for trajectories of forgetting and unlocking. Final evaluation:
    `notes/evaluation_plan.md`.

- **GPU, estimated GPU-hours:** one rented RTX 3090 (Vast.ai, on-demand). Estimates at the
  throughput measured in session 0 on 2026-11-30 (median 57,505 tokens/s, `notes/session0/`; the
  version 3 table assumed about 75,000 tokens/s). T should be faster because the frozen transformer
  needs no weight gradients:

  | Item | GPU-hours (estimate) |
  |---|---:|
  | Session 0: setup, data regeneration, checks, smoke run | 1.30 (measured) |
  | Setup of each new instance (install, data regeneration, checks) | about 0.9 (52 min in session 0) |
  | Three learning-rate pilots (150M tokens each) | 3 × 0.73 |
  | Noise pilot (150M tokens) | 0.73 |
  | R1, R2, T (1B tokens each) | at most 3 × 4.83 |
  | Re-warm check (250 steps, 41M tokens) | 0.20 |
  | Optional T pilots (150M tokens, 1× and 2× the rate) | 2 × 0.73 |
  | `torch.compile` warm-up (355 s measured, about 9 runs) | about 0.9 |
  | Total with one Day-1/Day-2 setup, without the optional T pilots | about 20.7 |
  | Total with a second setup and the optional T pilots | about 23.1 |

  Final evaluation runs on the Mac, not on the GPU. Hard cap: **30 GPU-hours** (raised from 20 on
  2026-11-30, see "Changes after version 3") or **10 $** (raised from 6 $ the same day) for the whole
  project, whichever comes first; at the 0.217 $/h of session 0 the hour cap binds first (30 h ≈ 6.5 $). The rented offer
  should cost at most 0.30 $/h. Priority if time or budget runs short: R1 and R2, then
  the noise pilot, then T, then the re-warm check, then the optional T pilots.

- **Pilot, correctness check, ablation:**
  - Correctness checks done on the Mac (`notes/training_changes.md`, ledger): weights-only
    loading (step-0 English loss 2.796270 = course protocol), exact mixture share, identical weights
    after interrupt-and-resume, no data repetition, 60-step mini-run with the real data, tables-only
    option (frozen parameters bit-identical, 58,720,256 trainable).
  - GPU session 0 (2026-11-30): a 30-step run (`scripts/run_adapt.sh smoke`) with `--compile`, bf16
    and FlashAttention, checking step-0 losses, throughput, peak memory and compile time.
  - Learning-rate pilots: three 150M-token runs on 100% Italian, each with its own short WSD
    schedule, peak learning rates at 1/4, 1/2 and 1× the original ones (Muon 8e-4, AdamW 6e-4).
    Selection rule: the lowest Italian dev loss at the end of the pilot; if two are within 0.01, the
    one with the lower English validation loss. The same rates are then used for R1, R2 and T.
  - **Noise pilot:** the winning pilot repeated on a different Italian slice, starting at train token
    1,050,000,000 (the last 150M train tokens, which no main run reads; `--ita-start-token`). A
    different seed alone would change almost nothing: the loaders read the data in order and dropout
    is 0, so the seed does not change what the model sees. The pair gives D (training-noise
    reference) and the question 2 noise references. Both pilots are evaluated on the Italian dev
    loss (all 1,221 windows), the English validation loss and the Italian twin tasks, never on the
    test split. It is measured at 150M tokens, not 1B, so it is only an indication.
  - **Re-warm check:** the first 250 steps of R1's exact schedule (same peak rates, same warmup), on
    English replay only. Its English validation loss at step 250, compared with R1's at step 250,
    separates forgetting caused by re-warming the learning rate from forgetting caused by Italian.
  - Optional T pilots (only if budget remains; `run_adapt.sh tpilot_1x`, `tpilot_2x`): tables-only,
    150M tokens, at 1× and 2× the chosen rate; if 2× is clearly better, T's verdict carries a note
    that its rate was not tuned.
  - Recommended, no GPU: a manual audit of 50 random ARC-Easy-ita items (seed 1234), each tagged
    answerable / translation error / ambiguous, plus whether the answer is a cognate of the English
    one; reported as a limitation of question 2.

- **Analyses planned in advance (no GPU, on the Mac):**
  - question 2 as above (`scripts/analyze_unlocking.py`, to be rewritten with margins, strata,
    dose-response, transition table, noise references and the reversed verdict);
  - per-token loss change on the Italian dev set from R0 to each run, grouped by token type:
    fragments of accented letters, function words (articles, prepositions; word level, because the
    tokenizer splits 36 of 69 of them), frequency bands (`scripts/analyze_token_loss.py`);
  - forgetting curves: English validation and Italian dev loss every 250 steps for R1, R2 and T,
    against total tokens and against Italian tokens (`scripts/plot_curves.py`): does English drop
    right after the learning rate re-warms, and does replay change that shape? Snapshots at
    25/50/75% add the out-of-distribution English loss and question 2 along the run, if time allows;
  - weight change per module from R0 to R1 and T (`scripts/analyze_weight_change.py`), descriptive
    only: Muon normalises its updates, so the size of a change reflects the optimizer and learning
    rate as much as the importance of a module;
  - fraction of clipped steps per run (gradient norm above the clip of 1.0), counted at every step
    during training.

- **Stopping conditions and checkpoint saving** (automatic in `train_adapt.py`, implemented and
  tested before the first pilot):
  - stop on a non-finite training loss or gradient norm;
  - after warmup, stop if the Italian dev loss is above its step-0 value for two consecutive
    evaluations (the re-warm spike ends long before the first evaluations at steps 250 and 500);
  - stop if the English validation loss is non-finite, or more than 3.0 nats above its step-0 value
    while the Italian dev loss is not lower than at the previous evaluation (divergence, not
    forgetting: large English forgetting alone is a result and never stops a run);
  - a stopped run writes a "stopped" event with the reason and keeps its last checkpoint;
  - stop all GPU work at the GPU-hour or cost cap; never change settings of a running run; any
    restart is a new ledger row;
  - `latest.pt` every 500 steps (about 82M tokens); after an interruption, resume with `--resume`
    and declare the repeated work; `final.pt` with sha256; checkpoints are copied to the Mac and the
    instance is destroyed after the last session.

- **Final evaluation / untouched test plan:** `notes/evaluation_plan.md`. The Italian test split is
  opened once per model, with `WITH_TEST=1 DEVICE=cpu bash scripts/evaluate_all.sh`, for R0, R1, R2
  and T, all on the Mac CPU in fp32 (about 2 h per model, estimated; measured on R0 first); B and
  the noise pilots get only the evaluations listed above. Mac schedule: R0 as soon as the item
  margins are saved (2026-12-02, while the GPU trains); noise pilots 2026-12-02/03; R1, R2, T as
  each finishes, by 2026-12-06. If the Mac cannot finish by 2026-12-06, all models are evaluated on
  the GPU in bf16 instead, never a mix. Pilots and decisions use the dev set only. The frozen
  prompts are graded blind. One training seed per run: results are labelled preliminary.

- **Primary references and code revisions:**
  - Code: this repository (course base `v1.0.2` plus our commits); the exact commit is recorded in
    every `summary.json` and run log.
  - Data: FineWeb2 (HuggingFaceFW/fineweb-2 dataset card, revision `af9c133`); Ultra-FineWeb
    (openbmb/Ultra-FineWeb, revision `02c8564`).
  - Benchmarks: ItaEval (Attanasio et al., CLiC-it 2024, https://aclanthology.org/2024.clicit-1.117;
    RiTA-nlp/ita-eval @ `1844a8f`); XCOPA; ItaCoLA; lm-evaluation-harness @ `d6de816`.

- **Known risks or uncertainties:**
  - Throughput, compile time and peak VRAM on the 3090 are unmeasured (fallback budget above).
  - Gradient clipping: the Mac mini-run had gradient norms of 4–9 against a clip of 1.0 (batches 80×
    smaller than on the GPU). Adam and Muon normalise their updates, so clipping does not simply
    lower the learning rate; it changes how much each step weighs in the optimizer's running
    averages. We count clipped steps and report the fraction, without claiming an effect.
  - Learning-rate choice: picking the best of three short pilots is optimistic (the winner's
    advantage is partly luck), a rate that is best at 150M tokens tends to be too high for 1B, and
    the selection looks at forgetting only to break ties; it is chosen without replay and with all
    parameters, and may not be optimal for R2 or T.
  - Data-quality confound: the English data of the 50B is classifier-selected, the Italian data is
    not.
  - HellaSwag-ita and ARC-Easy-ita are machine translations; XCOPA-it is human-translated, ItaCoLA
    native. A bad translation can make an item unanswerable in Italian, which lowers recovery for
    both K and U (the ARC-Easy-ita audit estimates how often).
  - In T the input embedding is also the output layer (tied weights), so T can still change English
    predictions; "frozen transformer" is not "frozen English".
  - One training seed; the noise reference is a single pair at 150M tokens.
  - Decontamination cannot search benchmark texts shorter than 8 words (most ItaCoLA sentences).
  - Scope: several measurements need code that is not written yet (list below); if time runs short,
    B and the snapshot analyses are dropped first and the omission is reported.
  - Whether this proposal needs instructor approval is still an open question
    (`notes/instructor.md`).

## Code this proposal depends on (status on 2026-11-28)

| Code | Needed for | Needed by |
|---|---|---|
| `train_adapt.py`: `--ita-start-token`, English-only replay (`--replay 1`), per-step clipped-step count, automatic stops, snapshots; `run_adapt.sh` presets (`noise`, `rewarm`, `tpilot_1x`, `tpilot_2x`, `PILOT_TOKENS`) | pilots and runs | before the first pilot (PR #10) |
| `evaluate_loss_ita.py`: per-window losses for dev, test and English validation; block-bootstrap SE | all loss criteria | 2026-12-02 |
| `evaluate_items.py`: per-choice log-likelihoods, choice lengths, margins, recomputed metric check; F_OOD | questions 1 and 2 | 2026-12-02 (before the full R0 item run) |
| `analyze_unlocking.py` rewrite; paired comparisons (McNemar, bootstrap) | questions 1 and 2 | 2026-12-05 |
| Loss-only script for B | question 3 | 2026-12-05 |

## Changes from version 1 (2026-11-27), after the first two reviews

| Change | Reason |
|---|---|
| Question 1: precondition that forgetting is measurable, noise floors, intervals for the ratios | Ratios are meaningless when F(R1) is tiny |
| Question 1: framed "at equal compute", Italian-token diagnostic | R2 sees 10% fewer Italian tokens |
| Question 2: comparison at equal initial margin, effect-size threshold, equivalence for "refuted", reversed verdict, transition table, noise baseline, English after | K items are easier, so the old test favoured "unlocking"; correct→wrong changes were hidden; the old analysis reported "mixed" for a reversed effect |
| Paired tests (McNemar, bootstrap) and paired loss standard errors | The same items and windows are scored by every model |
| Question 3: frequency control B, caveat on T's learning rate | Part of T's gain may be only token-frequency re-weighting |
| Noise pilot on a different data slice | Only way to estimate run-to-run noise; a seed change alone changes nothing here |
| R3 dropped; optional T pilot | Spend spare budget on noise and T |
| Final evaluation on the Mac CPU fp32 | Free, more precise, same setup as the R0 references |
| Automatic stopping rules, clipped-step logging | Nobody watches the runs at night; a diverging run wastes paid hours |
| Clipping statement corrected; weight change marked descriptive | Clipping does not simply lower the learning rate of Adam/Muon; Muon normalises update sizes |
| Pilots of 75M tokens in the fallback | Keep the pilot share of the budget when runs shrink |

## Changes from version 2, after the second two reviews

| Change | Reason |
|---|---|
| English stop only on divergence (+3 nats while Italian is not improving), not at +1 nat | Large forgetting is the result we measure; the old rule could stop R1 |
| Stop rules required before the first pilot | The 1× pilot is the run most likely to diverge |
| Noise floor = max(2 · block-bootstrap SE, 0.05 nats); the noise-pilot difference D is an extra condition, not the floor; ratio intervals labelled "evaluation noise only" | A single pair has one degree of freedom; a window bootstrap does not see training noise |
| Ratios only if F(R1) ≥ 3 · N_E | Ratios of small, noisy numbers are unstable |
| Out-of-distribution English forgetting (HellaSwag endings) in the "confirmed" condition, replacing the weak benchmark guard | The replay shares the validation distribution; McNemar on English benchmarks almost always passes |
| Precondition based on the Italian test loss, with a stated outcome if it fails | ARC-Easy-ita starts near chance and may not move |
| Question 2: HellaSwag decides, ARC-Easy supporting; tertiles instead of quintiles; dose-response check; guessing and noisy-margin limits stated; Δ of the noise pilots | ARC-Easy is too small for a decisive interval; sparse strata; lucky guesses dilute Δ |
| Margin defined as in lm-eval (summed log-likelihood, or divided by length in characters) and checked against lm-eval's metrics | The definition must match the metric |
| B: loss-only script, 20M tokens, L2 penalty | The model has no output bias, so B cannot go through the benchmark tools; 2M tokens give extreme biases to rare tokens |
| Re-warm check (250 steps on English only) and ARC-Easy-ita audit | Cheap answers to "is forgetting caused by re-warming?" and "are the translations answerable?" |
| Model-only snapshots at 25/50/75% | Trajectories at no GPU cost |
| Dates aligned (session 0 is a hardware check; freeze before the pilots), `DEVICE=cpu` explicit, Mac evaluation schedule, budget recounted with the compile warm-up and the price cap | Inconsistencies found by the reviewers |
| Limits added: winner's curse of the pilot choice, selection ignores forgetting, clipping on tables alone in T; list of code still to write | Honest scope |

## Changes after version 3

| Date | Change | Reason |
|---|---|---|
| 2026-11-30 | GPU-hour cap raised from 20 to 30 and cost cap from 6 $ to 10 $; GPU table re-estimated at the measured 57,505 tokens/s; R1, R2 and T keep 1B tokens | Session 0 measured 57,505 tokens/s instead of the assumed 75,000; at 1B tokens the plan needs about 20.7–23.1 GPU-hours. Team decision. |

## Experiment ledger

All runs and checks are recorded in `notes/LEDGER.md` (control R0, R1, R2, T, B, pilots, re-warm
check), including failed runs.
