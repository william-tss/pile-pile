# Changes to the training code (Phase 5A)

Each change: what it does, why, how it is checked.

## `train.py --init-weights PATH` (2026-11-25)

**What.** Starts a new training stage from the model weights of a trusted checkpoint:
only `state["model"]` is loaded. The optimizer is new (empty MuonAdamW state), the step
counter starts at 0, and the learning-rate schedule is the one given on the command line
(warmup, stable, linear decay to zero). Data positions and RNG states of the checkpoint are
ignored.

**Why.** Track F adapts the 50B English model to Italian with continued pretraining. `--resume`
would also restore the English optimizer state, the finished schedule (learning rate already
at zero) and the English data positions, and the rules forbid using it to start an adaptation.

**Checks done by the code** (`load_initial_weights` in `train.py`):

- architecture: every non-runtime field of the checkpoint's `model_config` must equal the model
  built by `train.py` (course architecture, context 2,048); only `attn_backend`, `loss_backend`,
  `ce_chunk_size`, `gradient_checkpointing` may differ, since they choose kernels or memory
  strategies and do not change the computed function;
- tensors: same names and shapes, nothing missing or extra, then `load_state_dict(strict=True)`;
- `--init-weights` together with `--resume` is refused;
- `--seq-len` may be shorter than 2,048 (useful for small tests on the Mac).

**Lineage.** The run records `init_weights` = {path, sha256, source completed steps, source
training tokens} in the `start` event of `metrics.jsonl` and in `schedule` inside every
checkpoint it saves. Resuming such a run keeps the recorded lineage.

**Tests** (`tests/test_init_weights.py`):

```bash
.venv/bin/python -m unittest tests.test_init_weights -v                       # fast, tiny model
RUN_50B_INIT_CHECK=1 .venv/bin/python -m unittest tests.test_init_weights -v  # + real 50B (~2 min)
```

- tiny model: every tensor copied, lineage correct, runtime-only fields allowed, architecture
  mismatch / missing tensor / extra tensor / non-training file refused, parser default unchanged;
- real 50B (run on 2026-11-25, Mac CPU fp32): 146,496,016 parameters, sha256 equal to the
  manifest, 49,999,872,000 source tokens, and the validation loss right after loading is
  **2.796270**, equal to `scripts/evaluate_loss.py` on the original checkpoint with the same
  settings (2.796269528567791, tolerance 1e-6). The training log value on GPU in bf16 is
  2.799718 (difference 0.0034, expected from bf16 vs fp32).

**Not covered yet.** The full `main()` path with `--init-weights` needs prepared training data;
it is exercised in the Phase 5C mini-run on the Mac. `scripts/train.sh` is unchanged and still
launches only scratch or `--resume` runs; the adaptation launcher comes with the Italian data
and mixture options.

## `train_adapt.py`: continued pretraining with Italian data and English replay (2026-11-25)

**What.** A separate training script for the adaptation stage. It reuses `train.py`'s loader,
MuonAdamW optimizer, WSD schedule (`wsd_lr`), `evaluate`, `save_checkpoint` and
`load_initial_weights`, and leaves the course recipe in `train.py` unchanged.

**Why a separate script.** `train.py`'s `main()` is built around the English curriculum (fixed
file names, fixed L2/QA/style mixture, metadata checks that reject other data). Adapting it
would rewrite most of that function; a separate script keeps the course recipe and its checks
intact and makes our stage short and testable. Cost: the inner training loop exists twice;
the tests below check the behaviour that matters.

**Behaviour.**

- Starts from `--init-weights` (weights only) or continues this run with `--resume latest.pt`;
  exactly one of the two.
- Data: `--ita-dir` (a `prepare_data_ita.py` corpus; train.bin/dev.bin sha256 must match its
  metadata), `--replay-dir` (course `prepare_data.py` corpus; `stage1_l2.bin` is the replay),
  `--val-file` (frozen course validation, sha256 checked).
- Mixture: `--replay r`; micro-batch k is English if floor((k+1)·r) > floor(k·r). The English share
  is exact up to one micro-batch on every prefix, deterministic, and Italian is read in the same
  order for every r (R2 sees a prefix of R1's Italian stream).
- No data repetition: the run refuses to start if a source is too small for the schedule, and
  stops if a loader would wrap.
- Schedule: linear warmup (`--warmup-tokens`), constant peak, linear decay to zero over the last
  `--decay-fraction` of the steps; separate peak LRs for Muon and AdamW; full-vocabulary softmax.
- Evaluation at step 0 and every `--eval-interval` steps: full-vocabulary CE on the first
  `--eval-sequences` × `--eval-seq-len` (default 2048, the course protocol) tokens of the Italian
  dev set and of the frozen English validation.
- Logs (`metrics.jsonl`): train loss overall and per language, tokens seen per language, LR,
  gradient norm, throughput, optimizer diagnostics; validation events; `complete` with the final
  checkpoint sha256. `status` file; `job.lock` prevents two jobs in one directory; a fresh run
  refuses a directory that already contains a run.
- Checkpoints: `latest.pt` every `--save-interval` steps, `final.pt` at the end, with the schedule,
  data hashes and the `init_weights` lineage. Resume checks every schedule, optimizer and data
  field and restores model, optimizer, scaler, loader positions, mixer position, token counters
  and RNG states.
- `--stop-after-steps N` stops after N steps without changing the schedule (tests, pilots on
  the Mac).

**Tests** (`tests/test_train_adapt.py`):

- tiny model, synthetic data, CPU: English share exact on every prefix (r = 0, 0.1, 0.25, 0.3);
  mixer resume continues the same sequence; **8 steps straight = 3 steps + resume + 5 steps,
  identical final weights**; token accounting (25% replay → 4 of 16 micro-batches English);
  step-0 dev loss equals `evaluate` on the initial model; LR factors per step; refusal of an
  existing run, of a resume with a different LR, of a schedule that would repeat data, of a
  changed corpus file;
- real 50B, opt-in (`RUN_50B_INIT_CHECK=1`, about 4.5 min on the Mac CPU): at step 0, with
  `data/ita_v2` and `data/eng_replay_v1`, the English validation loss is **2.796270**, equal to
  `scripts/evaluate_loss.py` on the original checkpoint; the 50B's loss on the Italian dev set
  (128 × 2048 tokens, CPU fp32) is **4.189227**; one training step runs.

**Mini-run on the Mac** (2026-11-25, `runs/mini_mac_replay10`, not a result for the report):

```bash
.venv/bin/python train_adapt.py --init-weights baselines/50b/final_l3_mix.pt --ita-dir data/ita_v2 \
  --replay-dir data/eng_replay_v1 --replay 0.1 --out-dir runs/mini_mac_replay10 --total-tokens 122880 \
  --micro-batch 4 --seq-len 512 --grad-accum 1 --warmup-tokens 20480 --decay-fraction 0.2 \
  --lr 1.5e-4 --muon-lr 2e-4 --eval-interval 20 --eval-sequences 16 --eval-batch 4 --save-interval 0 \
  --log-interval 10 --device mps --dtype fp32 --attn sdpa --loss-backend chunked
```

60 steps of 2,048 tokens (10% English) in 2.5 min on MPS. On 16 evaluation sequences: Italian
dev loss 4.068 → 3.819 → 3.688 → 3.607 (steps 0/20/40/60), English validation loss 2.884 → 2.965
→ 3.103 → 3.145. The whole chain works (loading, mixture, schedule, evaluation, final checkpoint).
Gradient norms were 4–9 (clipped at 1.0) versus about 0.5 at the end of the original 50B training;
batches here are 80× smaller than on the GPU, so this is only a point to watch in the GPU pilots.

**Not covered yet.** GPU-specific paths (`--compile`, FlashAttention, bf16, Liger) are exercised
only on the 3090; a launcher script for the GPU runs and the Phase 4 evaluation tools are next.

## `train_adapt.py --train-only tables` (2026-11-27)

**What.** Trains only the token-indexed lookup tables of MiniPLE, `token_embedding.weight`
(20,971,520 parameters; also the tied output layer) and `ple_embedding.weight` (37,748,736; the
per-layer embeddings), 58,720,256 of 146,496,016 parameters (40.1%). Every other parameter is frozen
(`requires_grad=False`), including the PLE context projection, attention, MLPs, norms and sinks.

**Why.** Research question 3 of the proposal (run T): is learning Italian mostly lexical?

**Optimizer.** The course MuonAdamW refuses an empty Muon group, so this mode uses
`torch.optim.AdamW` on the two tables with exactly the settings MuonAdamW gives them in full
training (MuonAdamW's auxiliary group is itself a `torch.optim.AdamW`): same peak learning rate
`--lr`, betas, eps 1e-8, no weight decay, fused on CUDA. Schedule, data, mixture and evaluation
are unchanged.

**Known difference from full training.** Gradient clipping (`--grad-clip`) is computed on the
trainable parameters only, i.e. on the tables in T and on all parameters in R1.

**Checks** (`tests/test_train_adapt.py`): after a tiny run only the two tables differ from the
initial weights (all other tensors bit-identical); the schedule records `trainable: tables` and
the trainable count; interrupt + resume gives identical weights; resuming without
`--train-only tables` is refused; the course model's tables total 58,720,256 parameters.
Mac smoke test on the real 50B (`runs/mini_mac_tables`, 30 steps × 2,048 tokens, MPS fp32): the
optimizer reports 58,720,256 trainable and 87,775,760 frozen parameters and the run completes.

## `train_adapt.py`: stop rules, clipped steps, start offset, English only, snapshots (2026-11-28)

**Why.** Proposal version 3 (`notes/proposal.md`): the runs must stop by themselves if they
diverge (nobody watches them at night), the noise pilot reads a different Italian slice, the
re-warm check trains on English only, and the clipped-step fraction and mid-run snapshots are
reported.

**What.**
- `--ita-start-token N` (default 0): the Italian train stream is read from token N. The
  no-repetition check uses the tokens after N; N is in the schedule and must match on resume.
- `--replay 1` is now allowed (English only). Italian dev is still evaluated.
- Clipped steps: every step whose gradient norm exceeds `--grad-clip` is counted on the device (no
  extra GPU sync); train events report `clipped_steps_window`, `steps_window` and
  `clipped_steps_total`; the count is saved in `latest.pt` and in the `complete` event.
- Automatic stops (rules in the module docstring and the proposal): non-finite gradient norm;
  non-finite validation loss; after warmup, Italian dev loss above its step-0 value for
  `--stop-ita-evals` (2) consecutive evaluations; English validation loss more than
  `--stop-eng-nats` (3.0) above step 0 while the Italian dev loss is not improving. A stop writes a
  `stopped` event with `reason` and `automatic: true`, the status file `stopped at step N: …`, keeps
  the previous `latest.pt`, writes no `final.pt`, and exits with status 3. The validation monitor
  (step-0 values, consecutive count) is saved in `latest.pt`, so the rules continue after a resume.
  A non-finite validation loss is logged as `null` (JSON has no NaN).
- `--snapshot-fractions 0.25,0.5,0.75`: model-only checkpoints (`model`, `model_config`, step and
  token counts; no optimizer) as `snapshot_stepNNNNN.pt`, with a `snapshot` event and sha256. About
  586 MB each.
- `scripts/run_adapt.sh`: new presets `noise` (from token 1,050,000,000), `rewarm` (r1's schedule,
  English only, 250 steps, Italian stop rule off), `tpilot_1x`, `tpilot_2x`; `PILOT_TOKENS`
  (default 150M, 75M in the fallback); r1, r2 and t save snapshots at 25/50/75%.

**Checks** (`tests/test_train_adapt.py`, tiny model on CPU): reading starts at the offset and the
loader position is offset + tokens read; a resume with a different offset and an offset that would
run out of data are refused; English-only run reads 0 Italian tokens; clipped steps are 0 with a
huge clip and 8/8 with a tiny one, also across interrupt + resume; a NaN validation and a
non-finite gradient each stop the run with exit status 3, a `stopped` event and no `final.pt`;
snapshots load strictly into `MiniPLE` and match their logged sha256; the stop rules on synthetic
evaluation sequences (no stop at step 0 or inside warmup, count reset by a good evaluation, large
English forgetting with improving Italian never stops, divergence with stalled Italian stops,
each rule can be disabled). `DRY_RUN=1` printed the expected arguments for every launcher preset.

Mac check on the real 50B (`runs/mini_mac_v3`, MPS fp32, 20 steps × 2,048 tokens, 10% replay,
`--ita-start-token 1050000000 --snapshot-fractions 0.5`): the run completes, one snapshot at step 10
(586,074,088 bytes), Italian dev loss 4.097 → 3.855 and English validation loss 2.815 → 2.906 on 8
evaluation windows (steps 0 → 20), no automatic stop, 20 of 20 steps clipped (gradient norms 4–8
with batches 80× smaller than on the GPU, as in the earlier mini-run).

## `train_adapt.py`: the data check covers only the steps a stopped run reads (2026-12-02)

**Why:** on GPU Day 2 the re-warm check (`scripts/run_adapt.sh rewarm`: R1's 1B-token schedule,
English only, `--stop-after-steps 250`) was refused at start: the "data is never repeated" check
asked for English tokens for the whole 6,103-step plan (999,915,521) although the run stops after
250 steps and reads 40,960,000. The English replay corpus has 250,000,001 tokens. No training
happened (exit 1 within a second).

**Change:** `schedule_for` checks the tokens of `min(total_steps, --stop-after-steps)` steps instead
of `total_steps`. The schedule itself (total steps, warmup, decay, learning rates) and the stored
`schedule` record are unchanged, so the re-warm check still follows R1's exact learning-rate
schedule. A `--resume` without the stop calls the check again for the whole plan and is refused
when the data would run out, so the never-repeat guarantee is kept.

**Checks:** new test `test_stopped_run_checks_only_the_data_it_reads` (tiny model on CPU): the
full English-only plan is refused, the same plan stopped after 3 steps runs and reads exactly
3 × 2 × 64 English tokens, and resuming it without the stop is refused. The test fails on the old
code with the same error as on the GPU. With the real data sizes and the exact `rewarm` arguments,
`schedule_for` accepts the stopped run (6,103 total steps, warmup 62, stable phase to step 4,882,
identical to R1's logged schedule) and still refuses the full plan. Full suite: 96 tests OK
(6 skipped); `scripts/check_starter.py` PASS.

## `scripts/run_adapt.sh`: preset `t_replay` (2026-12-10)

**Why.** Post hoc extra run, tables only with 10% English replay (`notes/t_replay_plan.md`).

**What.** New preset `t_replay`: T's command with `--replay 0.1`. `train_adapt.py` is unchanged.

**Checks.** `tests/test_run_adapt.py`: the command differs from T only in `--replay` and from R2 only in
`--train-only` (plus the output folder). `tests/test_train_adapt.py` already trains the tables with 25%
replay. Mac smoke test on the real 50B (ledger row `mini-mac-t-replay`):

```bash
.venv/bin/python train_adapt.py --init-weights baselines/50b/final_l3_mix.pt --ita-dir data/ita_v2 \
  --replay-dir data/eng_replay_v1 --replay 0.1 --train-only tables --out-dir runs/mini_mac_t_replay_lr025 \
  --total-tokens 61440 --micro-batch 4 --seq-len 512 --grad-accum 1 --warmup-tokens 20480 \
  --decay-fraction 0.2 --lr 1.5e-4 --muon-lr 2e-4 --eval-interval 20 --eval-sequences 16 --eval-batch 4 \
  --save-interval 0 --log-interval 10 --device mps --dtype fp32 --attn sdpa --loss-backend chunked
```

A first attempt at the full rate was stopped by the Italian dev rule (`mini-mac-t-replay-stopped`):

```bash
.venv/bin/python train_adapt.py --init-weights baselines/50b/final_l3_mix.pt --ita-dir data/ita_v2 \
  --replay-dir data/eng_replay_v1 --replay 0.1 --train-only tables --out-dir runs/mini_mac_t_replay \
  --total-tokens 61440 --lr 6e-4 --muon-lr 8e-4 --micro-batch 1 --grad-accum 2 --seq-len 1024 \
  --warmup-tokens 10240 --decay-fraction 0.2 --eval-interval 10 --eval-sequences 4 --save-interval 0 \
  --log-interval 10 --device mps --dtype fp32 --attn sdpa --loss-backend chunked --seed 1337
```
