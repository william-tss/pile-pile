# Experiment proposal (version 2, 2026-11-28, for review)

Filled from `templates/PROPOSAL.md`. Version 1 (2026-11-27) was reviewed by two independent
reviewers (a Claude subagent and Antigravity); this version applies the agreed corrections (list at
the end). After a second review it is frozen through a pull request before the first GPU run
(gate, 2026-12-01). Any later change is written in `notes/LEDGER.md` and here, with date and reason.

- **Team / authors:** Matteo Panchetti, William Tossici, Caterina Vespa.

- **Primary track:** F, starting condition 1: continued pretraining of the supplied 50B English
  base model on Italian, with a new optimizer and schedule.

- **Research questions:**
  1. **Replay (primary).** At equal compute (same steps and total tokens), how does a 10% share of
     English replay change the Italian gain and the English forgetting when the 50B is adapted to
     Italian?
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
  2. Part of the Italian task deficit is a language barrier, not missing knowledge: among items the
     50B gets wrong in Italian, those it answers correctly in English are more likely to become
     correct after adaptation than items of the *same initial Italian difficulty* that it also gets
     wrong in English.
  3. Much of the Italian gain comes from the token tables (Italian word pieces, accented-letter
     fragments, per-layer token memory), but not all of it (agreement, word order and register need
     the transformer). Part of what the tables learn is only a shift of token frequencies, which a
     single bias vector on R0's output can already capture. Freezing the transformer should limit
     English forgetting, but not remove it, because the input/output embedding is shared by both
     languages.

- **Primary metrics and exact success criteria.** R0 is the original 50B. All numbers below come
  from the final evaluation (`notes/evaluation_plan.md`), every model on the same machine and dtype:
  the Mac CPU in fp32 (the GPU in bf16 only as a fallback, then for all models).
  - Italian gain G(run) = Italian test loss of R0 − Italian test loss of the run (nats/token, all
    2,441 test windows of 2,048 tokens).
  - English forgetting F(run) = English validation loss of the run − that of R0 (course protocol,
    128 × 2,048).
  - Every loss difference comes with a **paired standard error**: the same windows are scored by
    both models, d_w = loss_run(w) − loss_R0(w), SE = sd(d_w) / √n (n = 2,441 Italian or 128
    English windows). Windows from the same document are not independent, so this SE is a lower
    bound and is labelled approximate.
  - **Noise floor** N_E, N_I (English, Italian): the larger of 2 × the paired SE and the absolute
    difference between the two noise pilots (same settings, different Italian data slice, below).
    An effect smaller than its noise floor is reported as "not measurable".
  - Benchmarks compared **item by item**: accuracies with McNemar's exact test on the same items,
    ItaCoLA `mcc` with a paired bootstrap over items (10,000 resamples); significant at p < 0.05.

  **Question 1 (replay):**
  1. *Precondition A, adaptation works:* G(R1) > N_I and G(R2) > N_I, and R1 is significantly above
     R0 on HellaSwag-ita `acc_norm` and on ARC-Easy-ita `acc`.
  2. *Precondition B, forgetting is measurable:* F(R1) > N_E. If not, question 1 is answered as
     "no measurable forgetting at 1B tokens with this schedule" (a result in itself), and the
     ratios below are not computed.
  3. Ratios f = F(R2) / F(R1) and g = G(R2) / G(R1), each with a 95% interval from a paired
     bootstrap over windows.
  4. *Confirmed* if f ≤ 0.5 **and** g ≥ 0.9 **and** R2 is not significantly worse than R1 on any
     English benchmark (HellaSwag, ARC-Easy, PIQA). The benchmark condition is needed because the
     replay comes from the same distribution as the English validation set, so the validation loss
     alone could favour R2 by construction.
  5. *Refuted* if f > 0.8 **or** g < 0.8.
  6. Otherwise *partially supported*, reported with the measured ratios and intervals.
  7. Diagnostic, not part of the verdict: Italian dev loss against *Italian tokens seen*, from the
     training curves, to separate the effect of replay from that of seeing fewer Italian tokens.

  **Question 2 (unlocking),** confirmatory on R1, on ARC-Easy (`acc`) and HellaSwag (`acc_norm`),
  the same items in English and Italian:
  - item groups defined on R0: K = correct in English, wrong in Italian ("known"); U = wrong in both
    ("unknown"); both groups are wrong in Italian at R0;
  - *margin* of an item for a model: score of the correct answer − best score of a wrong answer
    (the score is the log-likelihood used by that task's metric: raw for `acc`, normalised by length
    for `acc_norm`), so the margin says how close the model was to the right answer;
  - the K items are expected to be easier, so the comparison is made **at equal initial Italian
    margin**: K ∪ U items are split into five strata by R0's Italian margin (quintiles), and the
    statistic is Δ = the K − U difference in recovery rate (share answered correctly in Italian by
    R1), averaged over strata weighted by stratum size, with a 95% interval from a bootstrap over
    items within strata;
  - *confirmed* if Δ ≥ 5 percentage points and its 95% interval excludes 0, on both tasks;
  - *refuted* if the 90% interval of Δ lies within ±5 points on both tasks (no meaningful
    unlocking), or *refuted, reversed* if Δ is significantly negative on both tasks;
  - otherwise *mixed / inconclusive* (ARC-Easy has only 2,376 items, so its interval may be too wide
    to decide there; group sizes are known after the full R0 item run);
  - reported alongside, descriptive: the full transition table (all four R0 → R1 combinations for
    each group, including correct answers that become wrong), the gap closure C = (Italian score of
    R1 − Italian score of R0) / (English score of R0 − Italian score of R0), the unadjusted
    recovery rates, and a **noise baseline**: the share of items on which the two noise pilots
    disagree, i.e. how many items change answer without any systematic difference between models;
  - *transfer or replacement?* For K items recovered in Italian, the share that R1 still answers
    correctly in English (descriptive; English after adaptation is evaluated anyway);
  - R2 and T: same analysis, descriptive only.

  **Question 3 (where Italian is learned),** run T (tables only, below):
  - *frequency control* B: R0 plus one bias vector added to its output logits, fitted on the first
    2M tokens of the Italian train split (cross-entropy, all other weights fixed), evaluated like the
    other models; G(B) measures how much Italian gain comes only from re-weighting token
    frequencies;
  - *mostly lexical* if G(T) ≥ 0.7 · G(R1) **and** G(T) − G(B) > N_I (the tables learn more than
    frequencies); *needs the transformer* if G(T) < 0.3 · G(R1); otherwise intermediate;
  - T uses the learning rate chosen for full training (R1), including for the tied output layer; if
    that rate is too low for tables-only training, G(T) is under-estimated, so the verdict is "under
    R1's learning rate" unless the optional T pilot (below) has been run;
  - forgetting F(T) reported against F(R1) and F(R2), with the same noise floor.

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
  - The former optional R3 (25% English) is dropped: spare budget goes to the noise pilot and the
    optional T pilot.

- **Parameters:** 146,496,016 total, all active, no auxiliary heads. Trainable: 146,496,016 in R1
  and R2; 58,720,256 (40.1%) in T; 32,768 (one bias per vocabulary entry) in B. Peak VRAM: to
  measure in GPU session 0 (2026-11-30) with the course batch geometry (micro-batch 20, sequence
  2,048), designed for a 24 GB 3090.

- **Starting checkpoint and inherited budget:** `baselines/50b/final_l3_mix.pt`, sha256
  `957249a427b31e4237063cdc70d789551da6971c3da106a27a8c623d043a7898`, 305,175 completed steps,
  49,999,872,000 training tokens (Ultra-FineWeb L2/L3, seed 1337). Only its weights are loaded
  (`--init-weights`), never `--resume`; fresh optimizer and schedule; seed of the new stage 1337.

- **Data, tokenizer, splits, mixture, repeat exposure:**
  - Italian: `data/ita_v2` from FineWeb2 `ita_Latn` @ `af9c133`, no extra quality filters; train
    1,200,001,115 tokens (FineWeb2 train split), dev 2,501,360 and test 5,000,193 tokens (FineWeb2
    test split), document-disjoint, decontaminated against the four Italian evaluation tasks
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
    English validation, both 128 × 2,048 tokens. Final evaluation: `notes/evaluation_plan.md`.

- **GPU, estimated GPU-hours:** one rented RTX 3090 (Vast.ai, on-demand). Estimates at about
  75,000 tokens/s (handout estimate, to measure on 2026-11-30; T should be faster because the
  frozen transformer needs no weight gradients):

  | Item | GPU-hours (estimate) |
  |---|---:|
  | Session 0: setup, data regeneration, checks, smoke run | about 1.5 |
  | Three learning-rate pilots (150M tokens each) | 3 × 0.56 |
  | Noise pilot (150M tokens) | 0.56 |
  | R1, R2, T (1B tokens each) | at most 3 × 3.7 |
  | Optional T pilot (150M tokens) | 0.56 |
  | Total | about 15 |

  Final evaluation runs on the Mac, not on the GPU. Hard cap: 20 GPU-hours or 6 $ for the whole
  project, whichever comes first. Priority if time or budget runs short: R1 and R2, then T, then
  the optional T pilot.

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
  - **Noise pilot:** the winning pilot repeated on a different Italian slice, the last 150M train
    tokens (which no main run reads). A different seed alone would change almost nothing: the
    loaders read the data in order and dropout is 0, so the seed does not change what the model
    sees. The difference between the two pilots estimates how much the losses and item-level
    answers move with the data sample (plus GPU non-determinism); it feeds the noise floors and the
    question 2 noise baseline. It is measured at 150M tokens, not 1B, so it is only an indication.
  - Optional T pilot (only if budget remains after R1, R2 and T): tables-only at 2× the chosen
    rate, 150M tokens, compared with the matching R1-rate tables-only curve; if clearly better, T's
    verdict carries a note that its rate was not tuned.
  - Optional, team to decide: a short audit of 50 translated ARC-Easy-ita items (are they
    answerable?), and a pilot that re-warms the learning rate on English only, to separate
    "forgetting from the new language" from "forgetting from re-warming".

- **Analyses planned in advance (no GPU, on the Mac):**
  - question 2 as above (`scripts/analyze_unlocking.py`, to be updated with margins, strata,
    transition table, noise baseline and the reversed verdict);
  - per-token loss change on the Italian dev set from R0 to each run, grouped by token type:
    fragments of accented letters, function words (articles, prepositions; word level, because the
    tokenizer splits 36 of 69 of them), frequency bands (`scripts/analyze_token_loss.py`);
  - forgetting curves: English validation and Italian dev loss every 250 steps for R1, R2 and T,
    against total tokens and against Italian tokens (`scripts/plot_curves.py`): does English drop
    right after the learning rate re-warms, and does replay change that shape?
  - weight change per module from R0 to R1 and T (`scripts/analyze_weight_change.py`), descriptive
    only: Muon normalises its updates, so the size of a change reflects the optimizer and learning
    rate as much as the importance of a module;
  - fraction of clipped steps per run (gradient norm above the clip of 1.0), logged during training.

- **Stopping conditions and checkpoint saving:**
  - automatic stops in `train_adapt.py` (to implement before 2026-12-02): non-finite loss or
    gradient norm; after warmup, Italian dev loss above its step-0 value for two consecutive
    evaluations; English validation loss non-finite or more than 1.0 nat above its step-0 value.
    A stopped run writes a "stopped" event with the reason and keeps its last checkpoint;
  - stop all GPU work at the GPU-hour or cost cap; never change settings of a running run; any
    restart is a new ledger row;
  - `latest.pt` every 500 steps (about 82M tokens); after an interruption, resume with `--resume`
    and declare the repeated work; `final.pt` with sha256; checkpoints are copied to the Mac and the
    instance is destroyed after the last session.

- **Final evaluation / untouched test plan:** `notes/evaluation_plan.md`. The Italian test split is
  opened once per model, with `WITH_TEST=1 bash scripts/evaluate_all.sh`, for R0, R1, R2, T and B,
  all on the Mac CPU in fp32 (about 2 h per model, estimated; to measure on R0 first). If the Mac
  cannot finish by 2026-12-06, all models are evaluated on the GPU in bf16 instead, never a mix.
  Pilots and decisions use the dev set only. The frozen prompts are graded blind. One training seed
  per run: results are labelled preliminary.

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
    averages. We log the fraction of clipped steps and report it, without claiming an effect.
  - Data-quality confound: the English data of the 50B is classifier-selected, the Italian data is
    not.
  - HellaSwag-ita and ARC-Easy-ita are machine translations; XCOPA-it is human-translated, ItaCoLA
    native. A bad translation can make an item unanswerable in Italian, which lowers recovery for
    both K and U.
  - In T the input embedding is also the output layer (tied weights), so T can still change English
    predictions; "frozen transformer" is not "frozen English".
  - One training seed; the noise pilot is a single pair at 150M tokens. The learning rate is chosen
    without replay and with all parameters, and may not be optimal for R2 or T.
  - The replay and the English validation come from the same distribution (handled by the English
    benchmark condition in question 1).
  - Decontamination cannot search benchmark texts shorter than 8 words (most ItaCoLA sentences).
  - Whether this proposal needs instructor approval is still an open question
    (`notes/instructor.md`).

## Changes from version 1 (2026-11-27), after the two reviews

| Change | Reason |
|---|---|
| Question 1: precondition that forgetting is measurable, noise floors, bootstrap intervals for the ratios | Ratios are meaningless when F(R1) is tiny |
| Question 1: English benchmarks in the "confirmed" condition | Replay shares the validation distribution |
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

## Experiment ledger

All runs and checks are recorded in `notes/LEDGER.md` (control R0, R1, R2, T, B, pilots), including
failed runs.
