# Experiment proposal (DRAFT, 2026-11-27)

Filled from `templates/PROPOSAL.md`. Items marked **TO DECIDE** carry a recommendation and its
reason; the team decides, then this file is frozen through a pull request before the first GPU
run (gate, 2026-12-01). Any later change is written in `notes/LEDGER.md` with date and reason.

- **Team / authors:** TO FILL.

- **Primary track:** F, starting condition 1: continued pretraining of the supplied 50B English
  base model on Italian, with a new optimizer and schedule.

- **Research questions:**
  1. **Replay (primary).** With the same training budget, how does a 10% share of English replay
     change the Italian gain and the English forgetting when the 50B is adapted to Italian?
  2. **Unlocking.** On the same questions the 50B answers 58.4% of ARC-Easy in English but 27.1% in
     Italian. Does Italian adaptation mainly *unlock* knowledge the model already has (it starts
     answering in Italian the questions it already answered in English), or does it improve
     uniformly?
  3. **Where Italian is learned.** MiniPLE has token-indexed lookup tables (the input/output
     embedding and the per-layer embeddings, PLE: 58,720,256 parameters, 40.1% of the model). Is
     learning a new language mostly lexical, i.e. can most of the Italian gain be obtained by
     training only these tables with the transformer frozen, and does that forget less English?

- **Hypotheses and mechanisms:**
  1. Training only on Italian moves the weights towards Italian statistics and away from English
     ones, so English loss rises ("forgetting"). Mixing 10% of English text the model has very likely
     already seen keeps a gradient signal that holds the English solution in place, so it should
     reduce forgetting at a small cost in Italian.
  2. Most of the Italian task deficit is a language barrier, not missing knowledge: items the 50B
     answers correctly in English are more likely to become correct in Italian after adaptation
     than items it answers wrongly in both languages.
  3. Much of the Italian gain comes from the token tables (Italian word pieces, accented-letter
     fragments, per-layer token memory), but not all of it (agreement, word order and register
     need the transformer). Freezing the transformer should also limit English forgetting, but not
     remove it, because the input/output embedding is shared by both languages.

- **Primary metrics and exact success criteria:** **TO DECIDE** (recommendations below). R0 is the
  original 50B; all numbers come from the final evaluation (`notes/evaluation_plan.md`, same
  machine and dtype).
  - Italian gain G(run) = Italian test loss of R0 − Italian test loss of the run (nats/token, all
    2,441 test windows).
  - English forgetting F(run) = English validation loss of the run − that of R0 (course protocol).

  Question 1 (replay):
  1. *Adaptation works* (precondition): G(R1) > 0 and G(R2) > 0, and HellaSwag-ita `acc_norm` and
     ARC-Easy-ita `acc` of R1 are above R0 by more than 2 standard errors of the difference.
  2. *Confirmed* if F(R2) ≤ 0.5 · F(R1) **and** G(R2) ≥ 0.9 · G(R1).
  3. *Refuted* if F(R2) > 0.8 · F(R1) **or** G(R2) < 0.8 · G(R1).
  4. Otherwise *partially supported*, reported with the measured ratios.

  Question 2 (unlocking), on ARC-Easy and HellaSwag (same items in both languages), for R1:
  - *gap closure* C = (Italian score of R1 − Italian score of R0) / (English score of R0 − Italian
    score of R0);
  - item groups defined on R0: K = correct in English and wrong in Italian ("known"); U = wrong in
    both ("unknown"); recovery rate = share of the group answered correctly in Italian by R1;
  - *confirmed* if the recovery rate of K exceeds that of U by more than 2 standard errors of the
    difference (two-proportion comparison) on both tasks; *refuted* if the difference is within
    2 standard errors on both; otherwise mixed. C is reported as a descriptive number.

  Question 3 (where Italian is learned), run T (tables only, below):
  - *mostly lexical* if G(T) ≥ 0.7 · G(R1); *needs the transformer* if G(T) < 0.3 · G(R1);
    otherwise intermediate;
  - forgetting reported as F(T) compared with F(R1) and F(R2).

  Ratios relative to R1 keep the criteria independent of the absolute size of the effects.
  Benchmarks and bits per byte are secondary evidence.

- **Control and treatments:**
  - R0: original 50B, no training (control for all questions).
  - R1: 100% Italian, 1B tokens, all parameters trained.
  - R2: 90% Italian / 10% English replay, 1B tokens, all parameters trained.
  - T: 100% Italian, 1B tokens, **only the token tables trained** (`token_embedding.weight`,
    `ple_embedding.weight`); every other parameter frozen, including the PLE context projection and
    all norms. Tables use AdamW as in R1 (same peak learning rate, betas, no weight decay); a plain
    `torch.optim.AdamW` is used because the course MuonAdamW requires a Muon group.
  - Held fixed: starting weights, total tokens, batch geometry, schedule, seed, the order of the
    Italian documents (R2 reads the first 90% of R1's Italian stream; T reads exactly R1's), and
    evaluation. R1 vs R2: only the English share changes. R1 vs T: only which parameters train.

- **Parameters:** 146,496,016 total, all active, no auxiliary heads. Trainable: 146,496,016 in R1
  and R2; 58,720,256 (40.1%) in T. Expected peak VRAM: TO MEASURE in the first GPU session with
  the course batch geometry (micro-batch 20, sequence 2,048), designed for a 24 GB 3090.

- **Starting checkpoint and inherited budget:** `baselines/50b/final_l3_mix.pt`, sha256
  `957249a427b31e4237063cdc70d789551da6971c3da106a27a8c623d043a7898`, 305,175 completed steps,
  49,999,872,000 training tokens (Ultra-FineWeb L2/L3, seed 1337). Only its weights are loaded
  (`--init-weights`); seed of the new stage: 1337.

- **Data, tokenizer, splits, mixture, repeat exposure:**
  - Italian: `data/ita_v2` from FineWeb2 `ita_Latn` @ `af9c133`, no extra quality filters; train
    1,200,001,115 tokens (FineWeb2 train split), dev 2,501,360 and test 5,000,193 tokens (FineWeb2
    test split), document-disjoint, decontaminated against the four Italian evaluation tasks
    (`notes/data_preparation.md`, sha256 there).
  - English replay: `data/eng_replay_v1/stage1_l2.bin`, 250,000,001 tokens of Ultra-FineWeb L2 @
    `02c8564` after the frozen validation (course `prepare_data.py`).
  - Tokenizer: the frozen course tokenizer (Italian costs about 1.7× the tokens of English).
  - Mixture: deterministic per micro-batch (`train_adapt.py --replay`).
  - Repeat exposure: none within our stage (enforced by `train_adapt.py`). The English replay is
    very likely text the 50B already saw once (not verified).

- **Training token budget, evaluation grid, learning-rate schedule:**
  - 1B tokens per run: 6,103 steps × 163,840 tokens (micro-batch 20 × 2,048 × accumulation 4),
    scheduled 999,915,520 tokens. R2: 899,932,160 Italian + 99,983,360 English.
  - **TO DECIDE, fallback:** if the measured throughput would make one run longer than about 5 h,
    R1, R2 and T all use 500M tokens (3,051 steps); never different budgets between them.
  - Schedule (**TO DECIDE**, recommendation): linear warmup over 10M tokens (62 steps, about 1% of
    the run), constant peak, linear decay to zero over the last 20% of the steps. Full-vocabulary
    softmax.
  - Peak learning rates: chosen by the pilots below, the same for R1, R2 and T.
  - Evaluation during training: every 250 steps, Italian dev (first 128 windows) and English
    validation, both 128 × 2,048 tokens. Final evaluation: `notes/evaluation_plan.md`.

- **GPU, estimated GPU-hours:** one rented RTX 3090 (on-demand instance). Estimates at about
  75,000 tokens/s (handout estimate, TO MEASURE on 2026-12-02; T should be faster because the
  frozen transformer needs no weight gradients): pilots 3 × 0.56 h; R1, R2, T at most 3.7 h each;
  data regeneration and checks about 1 h; final evaluation about 1–2 h. Total about 14–15
  GPU-hours, 1.4–4.5 $ at 0.10–0.30 $/h. **TO DECIDE:** hard cap of 20 GPU-hours / 6 $ for the
  whole project. Priority if time or budget runs short: R1 and R2 first, then T.

- **Pilot, correctness check, ablation:**
  - Correctness checks done on the Mac (`notes/training_changes.md`, ledger): weights-only
    loading (step-0 English loss 2.796270 = course protocol), exact mixture share, identical weights
    after interrupt-and-resume, no data repetition, 60-step mini-run with the real data.
  - To add before the GPU: the tables-only option with a test that frozen parameters stay
    bit-identical and the trainable count is 58,720,256; per-item benchmark outputs for question 2.
  - First GPU session: a short run (`--stop-after-steps`) with `--compile`, bf16 and FlashAttention,
    checking step-0 losses, throughput and peak memory, before the pilots.
  - **TO DECIDE, pilots:** three 150M-token runs on 100% Italian, each with its own short schedule,
    with peak learning rates at 1/4, 1/2 and 1× the original ones (Muon 8e-4, AdamW 6e-4). Selection
    rule: the lowest Italian dev loss at the end of the pilot; if two are within 0.01, the one with
    the lower English validation loss. The same rates are then used for R1, R2 and T.
  - The former optional extra R3 (25% English) is replaced by T; R3 only if R1, R2 and T are done
    within budget.

- **Analyses planned in advance (no GPU, on the Mac):**
  - question 2: item-level comparison of R0 and R1 (and R2, T) on the twin tasks;
  - per-token loss change on the Italian dev set from R0 to each run, grouped by token type:
    fragments of accented letters, function words (articles, prepositions), frequency bands; this
    links the result to what we observed (57% of accented letters split across tokens; "la sistema"
    agreement errors);
  - forgetting curves: English validation and Italian dev loss every 250 steps for R1, R2 and T
    (does English drop right after the learning rate re-warms, and does replay change that shape?);
  - weight change per module from R0 to R1 (relative norm of the change by layer and by parameter
    group), to see where full training moves the model, compared with what T can move.

- **Stopping conditions and checkpoint saving (TO DECIDE, recommendation):**
  - stop a run if the loss becomes non-finite (the code stops on a non-finite gradient norm) or if,
    after warmup, the Italian dev loss is above its step-0 value for two consecutive evaluations;
  - stop all GPU work at the GPU-hour or cost cap; never change settings of a running run; any
    restart is a new ledger row;
  - `latest.pt` every 500 steps (about 82M tokens); after an interruption, resume with `--resume`
    and declare the repeated work; `final.pt` with sha256; checkpoints are downloaded to the Mac and
    the instance is shut down after each session.

- **Final evaluation / untouched test plan:** `notes/evaluation_plan.md`. The Italian test split is
  opened once per model, with `WITH_TEST=1 bash scripts/evaluate_all.sh`, for R0, R1, R2 and T on
  the same machine and dtype (**TO DECIDE**: recommendation the GPU in bf16 on 2026-12-04). Pilots
  and decisions use the dev set only. The frozen prompts are graded blind. One seed per run:
  results are labelled preliminary.

- **Primary references and code revisions:**
  - Code: this repository (course base `v1.0.2` plus our commits); the exact commit is recorded in
    every `summary.json` and run log.
  - Data: FineWeb2 (HuggingFaceFW/fineweb-2 dataset card, revision `af9c133`); Ultra-FineWeb
    (openbmb/Ultra-FineWeb, revision `02c8564`).
  - Benchmarks: ItaEval (Attanasio et al., CLiC-it 2024, https://aclanthology.org/2024.clicit-1.117;
    RiTA-nlp/ita-eval @ `1844a8f`); XCOPA; ItaCoLA; lm-evaluation-harness @ `d6de816`.

- **Known risks or uncertainties:**
  - Throughput and peak VRAM on the 3090 are unmeasured (fallback budget above).
  - Gradient norms in the Mac mini-run were 4–9 against a clip of 1.0 (batches 80× smaller than on
    the GPU); if most steps are clipped on the GPU too, the effective learning rate is lower than the
    nominal one. To check in the pilots.
  - Data-quality confound: the English data of the 50B is classifier-selected, the Italian data is
    not.
  - HellaSwag-ita and ARC-Easy-ita are machine translations; XCOPA-it is human-translated, ItaCoLA
    native. Question 2 relies on the translated pair; a bad translation can make an item
    unanswerable in Italian, which lowers recovery for both groups K and U.
  - In T the input embedding is also the output layer (tied weights), so T can still change English
    predictions; "frozen transformer" is not "frozen English".
  - Single seed; the learning rate is chosen without replay and with all parameters, and may not be
    optimal for R2 or T.
  - Decontamination cannot search benchmark texts shorter than 8 words (most ItaCoLA sentences).
  - Team size and whether this proposal needs instructor approval are still open questions
    (`notes/instructor.md`).

## Experiment ledger

All runs and checks are recorded in `notes/LEDGER.md` (control R0, R1, R2, T, pilots, optional R3),
including failed runs.
